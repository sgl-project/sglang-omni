package main

// In-process local models for the app's tests (local.Services): a speech
// model that transcribes recordings (fakeTranscriptions) or streams
// (fakeStreamer), and a language model (fakeChat) behind llm.Client, as
// a remote service's backend is. They stand where the runtimes and the
// services are in the app, and keep what the tests read: the chat requests in the
// shape of an OpenAI request ({"messages": […], "stream": …}).

import (
	"context"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
)

// The models the fakes say they are.
var (
	fakeASRModel = local.Model{Kind: local.ASR, ID: models.ASRAccurate, Name: "Qwen3-ASR 1.7B (8bit)", Stream: true}
	fakeLLMModel = local.Model{Kind: local.LLM, ID: models.LLMBalanced, Name: "Qwen3.5 4B OptiQ (4bit)"}
)

// fakeLocal is local.Services over fakes: a nil ASR or Chat is a model
// that is not installed.
type fakeLocal struct {
	ASRP asr.Provider
	Chat local.Chat
	// MoreLLM are more language models installed (their opens get Chat).
	MoreLLM  []local.Model
	LLMModel local.Model
	// NoStream: its speech model gets the recording once it stops.
	NoStream bool
	// ASRFeatures: its speech model serves only these features (nil: all).
	ASRFeatures []string
}

// readyLocal is a speech model and a language model, both installed,
// which the tests that only read the pages never call.
func readyLocal() *fakeLocal {
	return &fakeLocal{ASRP: &fakeTranscriptions{}, Chat: &llm.Client{Backend: &fakeChat{}}}
}

func (f *fakeLocal) languageModel() local.Model {
	if f.LLMModel.ID != "" {
		return f.LLMModel
	}
	return fakeLLMModel
}

func (f *fakeLocal) Installed(kind local.Kind) []local.Model {
	switch {
	case kind == local.ASR && f.ASRP != nil:
		m := fakeASRModel
		m.Stream = !f.NoStream
		m.Features = f.ASRFeatures
		return []local.Model{m}
	case kind == local.LLM && f.Chat != nil:
		return append([]local.Model{f.languageModel()}, f.MoreLLM...)
	}
	return nil
}

func (f *fakeLocal) ASR(_ context.Context, id string) (asr.Provider, local.Model, error) {
	if f.ASRP == nil {
		return nil, local.Model{}, local.NotInstalledError(local.ASR, id)
	}
	return f.ASRP, fakeASRModel, nil
}

func (f *fakeLocal) LLM(_ context.Context, id string) (local.Chat, local.Model, error) {
	if f.Chat == nil {
		return nil, local.Model{}, local.NotInstalledError(local.LLM, id)
	}
	return f.Chat, f.languageModel(), nil
}

// withChat is s with chat as its language model (a fakeChat behind
// llm.Client, two attempts as sessions had).
func withChat(s *fakeLocal, chat *fakeChat) *fakeLocal {
	s.Chat = &llm.Client{Backend: chat, Retry: llm.RetryPolicy{MaxAttempts: 2}}
	return s
}

// fakeChat is a language model (llm.Backend): it answers each request
// with text (or texts in turn, the last repeating; or fails with an HTTP
// status), streamed in pieces when the request streams, and keeps the
// requests.
type fakeChat struct {
	reportedUSD *float64
	mu          sync.Mutex
	text        string
	texts       []string
	status      int
	delay       time.Duration
	// stall: after the text, the stream stays open until the request's end.
	stall bool
	// chunkDelay: between streamed pieces, instead of 5 ms; above
	// draftEvery, every piece publishes, so the card's draft is
	// deterministic under any load.
	chunkDelay time.Duration
	bodies     []map[string]any
	// onRequest runs after each request is recorded, before the response
	// (mute_e2e_test.go: is the output back by then?).
	onRequest func()
}

func (f *fakeChat) set(text string, status int) {
	f.mu.Lock()
	f.text, f.texts, f.status = text, nil, status
	f.mu.Unlock()
}

func (f *fakeChat) Info() llm.BackendInfo { return llm.BackendInfo{ID: fakeLLMModel.ID} }

func (f *fakeChat) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	f.mu.Lock()
	f.bodies = append(f.bodies, requestBody(req))
	text, status, delay, stall, chunkDelay := f.text, f.status, f.delay, f.stall, f.chunkDelay
	if len(f.texts) > 0 {
		text = f.texts[min(len(f.bodies), len(f.texts))-1]
	}
	f.mu.Unlock()
	if f.onRequest != nil {
		f.onRequest()
	}
	if delay > 0 {
		select {
		case <-time.After(delay):
		case <-ctx.Done():
			return llm.Response{}, &llm.Error{Code: llm.CodeCancelled, Err: ctx.Err()}
		}
	}
	if status != 0 {
		return llm.Response{}, llm.HTTPError(fakeLLMModel.ID, req.Model, status, "overloaded", 0)
	}
	if req.OnDelta != nil {
		if chunkDelay <= 0 {
			chunkDelay = 5 * time.Millisecond
		}
		rs := []rune(text)
		for i := 0; i < len(rs); i += 6 {
			req.OnDelta(string(rs[i:min(i+6, len(rs))]))
			time.Sleep(chunkDelay)
		}
	}
	if stall {
		// Note (Jiaxin Deng): the session ends a stream that is silent for 5 s, which the later steps of a test can take
		// on a slow machine.
		alive := time.NewTicker(time.Second)
		defer alive.Stop()
		for {
			select {
			case <-ctx.Done():
				return llm.Response{}, &llm.Error{Code: llm.CodeCancelled, Err: ctx.Err()}
			case <-alive.C:
				if req.OnDelta != nil {
					req.OnDelta("")
				}
			}
		}
	}
	return llm.Response{Text: text, FinishReason: llm.FinishStop, Model: fakeLLMModel.ID,
		Usage: llm.Usage{ReportedUSD: f.reportedUSD, PromptTokens: 120, CompletionTokens: 6, TotalTokens: 126}}, nil
}

// requestBody is req as the tests read it: an OpenAI chat request.
func requestBody(req llm.Request) map[string]any {
	msgs := make([]any, 0, len(req.Messages))
	for _, m := range req.Messages {
		msgs = append(msgs, map[string]any{"role": string(m.Role), "content": m.Content})
	}
	body := map[string]any{"messages": msgs, "stream": req.OnDelta != nil}
	if req.Model != "" {
		body["model"] = req.Model
	}
	if req.Temperature != nil {
		body["temperature"] = *req.Temperature
	}
	if len(req.Images) > 0 {
		body["images"] = req.Images
	}
	if req.Format == llm.FormatJSON {
		body["response_format"] = map[string]any{"type": "json_object"}
	}
	if req.Thinking != nil {
		body["thinking"] = *req.Thinking
	}
	return body
}

func (f *fakeChat) requests() []map[string]any {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]map[string]any(nil), f.bodies...)
}

// fakeTranscriptions is a speech model that transcribes a recording.
type fakeTranscriptions struct {
	mu    sync.Mutex
	text  string
	calls int
	size  int
}

func (f *fakeTranscriptions) Caps() asr.Caps { return asr.Caps{File: true} }

func (f *fakeTranscriptions) Transcribe(_ context.Context, req asr.FileRequest) (asr.Result, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls++
	f.size = len(req.Audio)
	return asr.Result{Text: f.text, Model: fakeASRModel.ID}, nil
}

func (f *fakeTranscriptions) setText(text string) {
	f.mu.Lock()
	f.text = text
	f.mu.Unlock()
}

func (f *fakeTranscriptions) count() int {
	n, _ := f.uploads()
	return n
}

func (f *fakeTranscriptions) uploads() (calls, size int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.calls, f.size
}

// fakeStreamer is a streaming speech model: a partial after three pieces
// of audio ("hello" unless partial says otherwise), the final on Finish.
type fakeStreamer struct{ final, partial string }

func (fakeStreamer) Caps() asr.Caps { return asr.Caps{Stream: true} }

func (f fakeStreamer) Open(context.Context, asr.StreamRequest) (asr.Stream, error) {
	return &fakeStream{final: f.final, partial: f.partial, ev: make(chan asr.Event, 16)}, nil
}

type fakeStream struct {
	mu      sync.Mutex
	final   string
	partial string
	sends   int
	ev      chan asr.Event
	closed  bool
}

func (s *fakeStream) Send([]byte) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.sends++
	if s.sends == 3 && !s.closed {
		text := s.partial
		if text == "" {
			text = "hello"
		}
		s.ev <- asr.Event{Kind: asr.EventPartial, Text: text}
	}
	return nil
}

func (s *fakeStream) Finish() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.closed {
		s.ev <- asr.Event{Kind: asr.EventFinal, Text: s.final, Result: asr.Result{Text: s.final, Model: fakeASRModel.ID}}
		s.closed = true
		close(s.ev)
	}
	return nil
}

func (s *fakeStream) Close() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.closed {
		s.closed = true
		close(s.ev)
	}
}

func (s *fakeStream) Events() <-chan asr.Event { return s.ev }

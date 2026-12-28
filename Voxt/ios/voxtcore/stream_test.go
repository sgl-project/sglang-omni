package voxtcore

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/asrtest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
)

type fakeStreamer struct {
	openCount atomic.Int32
	onOpen    func(ctx context.Context, req asr.StreamRequest) (asr.Stream, error)
}

func (f *fakeStreamer) Caps() asr.Caps { return asr.Caps{Stream: true, File: true} }

func (f *fakeStreamer) Open(ctx context.Context, req asr.StreamRequest) (asr.Stream, error) {
	f.openCount.Add(1)
	return f.onOpen(ctx, req)
}

type fakeFileOnlyProvider struct{}

func (fakeFileOnlyProvider) Caps() asr.Caps { return asr.Caps{File: true} }

type fakeLiveStream struct {
	events       chan asr.Event
	mu           sync.Mutex
	bytes        int
	closed       bool
	finished     bool
	salvage      string
	failOnFinish error
}

func newFakeLiveStream() *fakeLiveStream {
	return &fakeLiveStream{events: make(chan asr.Event, 16)}
}

func (s *fakeLiveStream) Send(pcm []byte) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return errors.New("closed")
	}
	s.bytes += len(pcm)
	if s.bytes >= 6400 {
		s.salvage = "partial so far"
		select {
		case s.events <- asr.Event{Kind: asr.EventPiece, Text: s.salvage}:
		default:
		}
	}
	return nil
}

func (s *fakeLiveStream) Finish() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed || s.finished {
		return nil
	}
	s.finished = true
	if s.failOnFinish != nil {
		s.events <- asr.Event{Kind: asr.EventError, Err: s.failOnFinish}
	} else {
		s.events <- asr.Event{
			Kind: asr.EventFinal,
			Text: "streamed final transcript",
			Result: asr.Result{
				Text:  "streamed final transcript",
				Lang:  "zh",
				Model: "fake-stream",
			},
		}
	}
	close(s.events)
	return nil
}

func (s *fakeLiveStream) Close() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.closed {
		s.closed = true
		if !s.finished {
			close(s.events)
		}
	}
}

func (s *fakeLiveStream) Events() <-chan asr.Event { return s.events }
func (s *fakeLiveStream) Salvage() string          { s.mu.Lock(); defer s.mu.Unlock(); return s.salvage }

func decodeReply[T any](t *testing.T, raw []byte) (T, *Error) {
	t.Helper()
	var r struct {
		Result T      `json:"result"`
		Error  *Error `json:"error"`
	}
	if err := json.Unmarshal(raw, &r); err != nil {
		t.Fatalf("unmarshal reply %s: %v", string(raw), err)
	}
	return r.Result, r.Error
}

func TestStreamingASRStartPushFinishLifecycle(t *testing.T) {
	live := newFakeLiveStream()
	streamer := &fakeStreamer{
		onOpen: func(ctx context.Context, req asr.StreamRequest) (asr.Stream, error) {
			if strings.Join(req.LanguageHints, ",") != "zh,en,yue" {
				t.Errorf("stream language hints %q", req.LanguageHints)
			}
			if req.SampleRate != asr.SampleRate {
				t.Errorf("unexpected sample rate %d", req.SampleRate)
			}
			return live, nil
		},
	}

	var calls Calls
	calls.newASR = func(req StreamStartRequest, client *http.Client) (asr.Provider, error) {
		return streamer, nil
	}

	startParams, _ := json.Marshal(StreamStartRequest{Preset: "doubao", Language: "zh", LanguageHints: []string{"zh", "en", "yue"}})
	startRes, startErr := decodeReply[StreamStartResult](t, calls.Call("s1", MethodStreamStart, startParams))
	if startErr != nil {
		t.Fatalf("stream start error: %+v", startErr)
	}
	if !startRes.Streaming || startRes.StreamID == "" {
		t.Fatalf("expected active stream, got %+v", startRes)
	}

	chunk := make([]byte, 6400) // 200ms 16kHz PCM16LE
	pushParams, _ := json.Marshal(StreamPushRequest{
		StreamID:  startRes.StreamID,
		PCMBase64: base64.StdEncoding.EncodeToString(chunk),
	})
	pushRes, pushErr := decodeReply[StreamPushResult](t, calls.Call("p1", MethodStreamPush, pushParams))
	if pushErr != nil {
		t.Fatalf("stream push error: %+v", pushErr)
	}
	if pushRes.BytesSent != 6400 {
		t.Fatalf("expected 6400 bytes sent, got %d", pushRes.BytesSent)
	}

	t0 := time.Now()
	finParams, _ := json.Marshal(StreamFinishRequest{StreamID: startRes.StreamID})
	finRes, finErr := decodeReply[SpeechResult](t, calls.Call("f1", MethodStreamFinish, finParams))
	if finErr != nil {
		t.Fatalf("stream finish error: %+v", finErr)
	}
	if finRes.Text != "streamed final transcript" || finRes.Language != "zh" {
		t.Fatalf("unexpected final result: %+v", finRes)
	}
	if time.Since(t0) > 200*time.Millisecond {
		t.Fatalf("stream finish took too long: %v", time.Since(t0))
	}
}

func TestMuseVoiceStreamFromPhone(t *testing.T) {
	endpoint := asrtest.WSServer(t, "/v1/asr/realtime", func(c *asrtest.Conn) {
		_, handshake := c.Read()
		var setup struct {
			Authorization struct{ AccessToken string }
			Keywords      []string
		}
		if json.Unmarshal(handshake, &setup) != nil || setup.Authorization.AccessToken != "Bearer mock-key" ||
			len(setup.Keywords) != 1 || setup.Keywords[0] != "Voxt" {
			t.Error("expected the selected service's key and the phone's dictionary")
		}
		c.WriteText(`{"sessionId":"phone"}`)
		if _, audio := c.Read(); len(audio) != 3200 {
			t.Errorf("received %d bytes", len(audio))
		}
		c.WriteText(`{"type":"transcript","transcript":"vox","final":false}`)
		if _, end := c.Read(); string(end) != `{"type":"endStream"}` {
			t.Errorf("expected endStream, got %q", end)
		}
		c.WriteText(`{"type":"transcript","transcript":"Voxt.","final":true,"audioProcessedMs":100}`)
	})
	var calls Calls
	start := call[StreamStartResult](t, &calls, "", MethodStreamStart, StreamStartRequest{
		Preset: "muse", Key: "mock-key", Endpoint: endpoint, Terms: []Term{{Term: "Voxt"}},
	})
	if start.Error != nil || !start.Result.Streaming || start.Result.StreamID == "" {
		t.Fatalf("start: %+v", start)
	}
	push := call[StreamPushResult](t, &calls, "", MethodStreamPush, StreamPushRequest{
		StreamID: start.Result.StreamID, PCMBase64: base64.StdEncoding.EncodeToString(asr.Silence(100 * time.Millisecond)),
	})
	if push.Error != nil || push.Result.BytesSent != 3200 {
		t.Fatalf("push: %+v", push)
	}
	end := call[SpeechResult](t, &calls, "", MethodStreamFinish, StreamFinishRequest{StreamID: start.Result.StreamID})
	if end.Error != nil || end.Result.Text != "Voxt." || end.Result.Model != "muse-voice-transcribe-1.0" {
		t.Fatalf("finish: %+v", end)
	}
}

func TestStreamingASRNonStreamingProviderReturnsFalse(t *testing.T) {
	var calls Calls
	calls.newASR = func(req StreamStartRequest, client *http.Client) (asr.Provider, error) {
		return fakeFileOnlyProvider{}, nil
	}
	startParams, _ := json.Marshal(StreamStartRequest{Preset: "openai"})
	res, err := decodeReply[StreamStartResult](t, calls.Call("s2", MethodStreamStart, startParams))
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if res.Streaming || res.StreamID != "" {
		t.Fatalf("expected non-streaming false, got %+v", res)
	}
}

func TestStreamingASRCancelClosesStreamWithoutLeak(t *testing.T) {
	live := newFakeLiveStream()
	var calls Calls
	calls.newASR = func(req StreamStartRequest, client *http.Client) (asr.Provider, error) {
		return &fakeStreamer{onOpen: func(context.Context, asr.StreamRequest) (asr.Stream, error) { return live, nil }}, nil
	}
	startParams, _ := json.Marshal(StreamStartRequest{Preset: "doubao"})
	startRes, startErr := decodeReply[StreamStartResult](t, calls.Call("sc1", MethodStreamStart, startParams))
	if startErr != nil || !startRes.Streaming {
		t.Fatalf("start failed: %+v %+v", startRes, startErr)
	}
	cancelParams, _ := json.Marshal(StreamCancelRequest{StreamID: startRes.StreamID})
	_, cancelErr := decodeReply[StreamCancelResult](t, calls.Call("sc2", MethodStreamCancel, cancelParams))
	if cancelErr != nil {
		t.Fatalf("cancel failed: %+v", cancelErr)
	}
	live.mu.Lock()
	closed := live.closed
	live.mu.Unlock()
	if !closed {
		t.Fatalf("expected underlying stream to be closed on cancel")
	}
}

func TestStreamingASRSalvagesTextWhenFinishFails(t *testing.T) {
	live := newFakeLiveStream()
	live.failOnFinish = errors.New("tail timeout")
	var calls Calls
	calls.newASR = func(req StreamStartRequest, client *http.Client) (asr.Provider, error) {
		return &fakeStreamer{onOpen: func(context.Context, asr.StreamRequest) (asr.Stream, error) { return live, nil }}, nil
	}
	startParams, _ := json.Marshal(StreamStartRequest{Preset: "doubao"})
	startRes, _ := decodeReply[StreamStartResult](t, calls.Call("sv1", MethodStreamStart, startParams))
	pushParams, _ := json.Marshal(StreamPushRequest{
		StreamID:  startRes.StreamID,
		PCMBase64: base64.StdEncoding.EncodeToString(make([]byte, 6400)),
	})
	_, _ = decodeReply[StreamPushResult](t, calls.Call("sv2", MethodStreamPush, pushParams))

	finParams, _ := json.Marshal(StreamFinishRequest{StreamID: startRes.StreamID})
	finRes, finErr := decodeReply[SpeechResult](t, calls.Call("sv3", MethodStreamFinish, finParams))
	if finErr != nil {
		t.Fatalf("expected salvage instead of error, got %+v", finErr)
	}
	if finRes.Text != "partial so far" {
		t.Fatalf("expected salvaged text, got %q", finRes.Text)
	}
}

func TestWarmupPreconnectsProviderEndpoint(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	var calls Calls
	calls.HTTP = srv.Client()
	params, _ := json.Marshal(WarmupRequest{
		Provider: &Provider{Preset: "custom", BaseURL: srv.URL, Model: "fake"},
	})
	res, err := decodeReply[WarmupResult](t, calls.Call("w1", MethodWarmup, params))
	if err != nil {
		t.Fatalf("warmup failed: %+v", err)
	}
	if !res.Warmed {
		t.Fatalf("expected warmed=true, got %+v", res)
	}
}

func TestShortTranscribeDisablesThinkingForLowLatency(t *testing.T) {
	var captured llm.Request
	backend := fakeChatter{fn: func(ctx context.Context, req llm.Request) (llm.Response, error) {
		captured = req
		return llm.Response{Text: "Clean output."}, nil
	}}
	req := ProcessRequest{
		Task:         "transcribe",
		Text:         "uh hello world test",
		MainLanguage: "en",
		Feature:      Feature{Cleanup: true},
	}
	res, err := transcribe(context.Background(), backend, nil, req, false)
	if err != nil {
		t.Fatalf("transcribe failed: %v", err)
	}
	if res.Text != "Clean output." {
		t.Fatalf("unexpected text %q", res.Text)
	}
	if captured.Thinking == nil || captured.Thinking.Mode != llm.ThinkOff {
		t.Fatalf("expected short transcribe to set Thinking=ThinkOff, got %+v", captured.Thinking)
	}
}

func TestTranscribeUsesChinesePromptWhenSpeechIsPredominantlyChinese(t *testing.T) {
	var captured llm.Request
	backend := fakeChatter{fn: func(ctx context.Context, req llm.Request) (llm.Response, error) {
		captured = req
		return llm.Response{Text: "<output>第一点明天开会，第二点发周报。</output>"}, nil
	}}
	req := ProcessRequest{
		Task:         "transcribe",
		Text:         "嗯，第一点我们明天开会，不对，后天开会，第二点把周报发给小李。",
		MainLanguage: "en",
		Feature:      Feature{Cleanup: true, Structure: true},
	}
	res, err := transcribe(context.Background(), backend, nil, req, false)
	if err != nil {
		t.Fatalf("transcribe failed: %v", err)
	}
	if res.Text != "第一点明天开会，第二点发周报。" {
		t.Fatalf("unexpected text %q", res.Text)
	}
	var sys string
	for _, m := range captured.Messages {
		if m.Role == "system" {
			sys = m.Content
		}
	}
	if !strings.Contains(sys, "基础清理") || !strings.Contains(sys, "结构整理") {
		t.Fatalf("expected zh-Hans cleanup+structure prompt for Chinese dictation even on English phone, got: %q", sys)
	}
}

func TestTranscribeStructureInjectsNaturalParagraphingGuidanceChineseAndEnglish(t *testing.T) {
	captureSystem := func(text, mainLang string, structure bool, userRules string) string {
		var captured llm.Request
		backend := fakeChatter{fn: func(ctx context.Context, req llm.Request) (llm.Response, error) {
			captured = req
			return llm.Response{Text: "<output>ok</output>"}, nil
		}}
		_, err := transcribe(context.Background(), backend, nil, ProcessRequest{
			Task:         "transcribe",
			Text:         text,
			MainLanguage: mainLang,
			Feature:      Feature{Cleanup: true, Structure: structure, Prompt: userRules},
		}, false)
		if err != nil {
			t.Fatalf("transcribe failed: %v", err)
		}
		for _, m := range captured.Messages {
			if m.Role == "system" {
				return m.Content
			}
		}
		return ""
	}

	zhSys := captureSystem("首先我觉得界面很简洁，其次分段也很自然。", "en", true, "口吻更亲切")
	if !strings.Contains(zhSys, "结构整理：") || !strings.Contains(zhSys, "空行") {
		t.Fatalf("expected Chinese natural paragraphing guidance when Structure=true, got: %q", zhSys)
	}
	if strings.Index(zhSys, "结构整理：") > strings.Index(zhSys, "附加规则：") {
		t.Fatalf("expected user rules after built-in natural paragraphing guidance")
	}

	zhNoStruct := captureSystem("首先我觉得界面很简洁。", "zh", false, "")
	if strings.Contains(zhNoStruct, "自动分段") {
		t.Fatalf("did not expect natural paragraphing guidance when Structure=false")
	}

	enSys := captureSystem("First the UI is super clean. Second the paragraph breaks feel natural.", "en", true, "")
	if !strings.Contains(enSys, "Structure:") || !strings.Contains(enSys, "blank lines") {
		t.Fatalf("expected English natural paragraphing guidance when Structure=true, got: %q", enSys)
	}
}

func TestTranscribeStructureSystemPromptIsCacheStableAcrossInputs(t *testing.T) {
	var systems []string
	backend := fakeChatter{fn: func(ctx context.Context, req llm.Request) (llm.Response, error) {
		for _, m := range req.Messages {
			if m.Role == "system" {
				systems = append(systems, m.Content)
			}
		}
		return llm.Response{Text: "<output>ok</output>"}, nil
	}}
	for _, sample := range []string{
		"明天见。",
		"今天讨论了三件事：第一是界面简洁度，第二是长短文自适应分段，第三是保留说话人原本的语气，最后确认一下周五上线时间。",
	} {
		_, err := transcribe(context.Background(), backend, nil, ProcessRequest{
			Task:         "transcribe",
			Text:         sample,
			MainLanguage: "zh",
			Feature:      Feature{Cleanup: true, Structure: true},
		}, false)
		if err != nil {
			t.Fatalf("transcribe failed: %v", err)
		}
	}
	if len(systems) != 2 || systems[0] != systems[1] {
		t.Fatalf("expected byte-identical system prompt across short and long inputs for KV cache reuse")
	}
}

type fakeChatter struct {
	fn func(ctx context.Context, req llm.Request) (llm.Response, error)
}

func (f fakeChatter) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	return f.fn(ctx, req)
}

func TestStreamingPushPreservesPerSegmentFinalFlag(t *testing.T) {
	live := newFakeLiveStream()
	live.events <- asr.Event{
		Kind: asr.EventPartial,
		Text: "Settled turn. Speaking now",
		Result: asr.Result{
			Text: "Settled turn. Speaking now",
			Segments: []asr.SpeakerSegment{
				{Speaker: "s1", Start: 100 * time.Millisecond, End: 900 * time.Millisecond, Text: "Settled turn.", Final: true},
				{Speaker: "s2", Start: 1000 * time.Millisecond, End: 1600 * time.Millisecond, Text: "Speaking now", Final: false},
			},
		},
	}

	var calls Calls
	calls.newASR = func(req StreamStartRequest, client *http.Client) (asr.Provider, error) {
		return &fakeStreamer{onOpen: func(context.Context, asr.StreamRequest) (asr.Stream, error) { return live, nil }}, nil
	}

	startParams, _ := json.Marshal(StreamStartRequest{Preset: "soniox", EnableSpeakerDiarization: true})
	startRes, startErr := decodeReply[StreamStartResult](t, calls.Call("sf1", MethodStreamStart, startParams))
	if startErr != nil || !startRes.Streaming {
		t.Fatalf("start failed: %+v %+v", startRes, startErr)
	}

	// Poll until readLoop consumes the pre-queued partial event (no time.Sleep).
	pushParams, _ := json.Marshal(StreamPushRequest{
		StreamID:  startRes.StreamID,
		PCMBase64: "",
	})
	var pushRes StreamPushResult
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		var pushErr *Error
		pushRes, pushErr = decodeReply[StreamPushResult](t, calls.Call("sf2", MethodStreamPush, pushParams))
		if pushErr != nil {
			t.Fatalf("push error: %+v", pushErr)
		}
		if len(pushRes.Segments) == 2 {
			break
		}
	}
	if len(pushRes.Segments) != 2 {
		t.Fatalf("expected 2 segments in streamPush, got %+v", pushRes.Segments)
	}
	if !pushRes.Segments[0].Final {
		t.Fatalf("expected settled segment 0 to have Final=true, got %+v", pushRes.Segments[0])
	}
	if pushRes.Segments[1].Final {
		t.Fatalf("expected provisional segment 1 to have Final=false, got %+v", pushRes.Segments[1])
	}

	// Finish forces all final segments to Final=true.
	finParams, _ := json.Marshal(StreamFinishRequest{StreamID: startRes.StreamID})
	finRes, finErr := decodeReply[SpeechResult](t, calls.Call("sf3", MethodStreamFinish, finParams))
	if finErr != nil {
		t.Fatalf("finish error: %+v", finErr)
	}
	if len(finRes.Segments) != 2 || !finRes.Segments[0].Final || !finRes.Segments[1].Final {
		t.Fatalf("expected all segments Final=true on finish, got %+v", finRes.Segments)
	}
}

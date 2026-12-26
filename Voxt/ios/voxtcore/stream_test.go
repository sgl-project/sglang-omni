package voxtcore

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/asrtest"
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

	startParams, _ := json.Marshal(StreamStartRequest{Preset: "doubao", Language: "zh"})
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

func TestStreamingASRReturnsErrorWhenFinishFailsEvenWithPartial(t *testing.T) {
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
	if finErr == nil {
		t.Fatalf("expected error so batch fallback runs on saved audio, got result %+v", finRes)
	}
	if finErr.Code != CodeSpeech {
		t.Fatalf("expected speech error code, got %+v", finErr)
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

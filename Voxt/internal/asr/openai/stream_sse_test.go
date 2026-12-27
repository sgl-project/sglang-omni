package openai

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

func TestHTTPStreamMOSSAndOpenAISSEEvents(t *testing.T) {
	var gotStreamField, gotAccept string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAccept = r.Header.Get("Accept")
		if err := r.ParseMultipartForm(4 << 20); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		gotStreamField = r.FormValue("stream")
		w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
		flusher, _ := w.(http.Flusher)
		events := []string{
			`data: {"type":"task.created","task_id":"t-1","status":"PROCESSING","model":"moss-transcribe-diarize-pro"}`,
			`data: {"type":"transcript.text.delta","delta":"[0.10][S01] 今天"}`,
			`data: {"type":"transcript.text.delta","delta":"下午三点开会。"}`,
			`data: {"type":"transcript.segment.done","content_index":0,"speaker":"S01","start":0.10,"end":2.45,"text":"今天下午三点开会。"}`,
			`data: {"type":"transcript.text.done","text":"今天下午三点开会。","segments":[{"speaker":"S01","start":0.10,"end":2.45,"text":"今天下午三点开会。"}],"meta_info":{"audio_duration_s":2.5}}`,
		}
		for _, ev := range events {
			fmt.Fprintf(w, "%s\n\n", ev)
			if flusher != nil {
				flusher.Flush()
			}
		}
	}))
	defer srv.Close()

	c, err := New(asr.Config{
		Endpoint:   srv.URL + "/v1/audio/transcriptions",
		Model:      "moss-transcribe-diarize-pro",
		Key:        "test-key",
		HTTPClient: srv.Client(),
	})
	if err != nil {
		t.Fatal(err)
	}
	c.ResponseStream = true

	res, err := c.Transcribe(context.Background(), asr.FileRequest{Audio: asr.Silence(time.Second)})
	if err != nil {
		t.Fatalf("Transcribe SSE failed: %v", err)
	}
	if gotStreamField != "true" {
		t.Fatalf("stream field = %q, want true", gotStreamField)
	}
	if !strings.Contains(gotAccept, "text/event-stream") {
		t.Fatalf("Accept header = %q, want text/event-stream", gotAccept)
	}
	if res.Text != "今天下午三点开会。" {
		t.Fatalf("res.Text = %q, want 今天下午三点开会。", res.Text)
	}

	// Diarize over SSE preserves structured speaker segments and timestamps.
	dres, err := c.Diarize(context.Background(), asr.FileRequest{Audio: asr.Silence(time.Second)})
	if err != nil {
		t.Fatalf("Diarize SSE failed: %v", err)
	}
	if len(dres.Segments) != 1 || dres.Segments[0].Speaker != "S01" || dres.Segments[0].Text != "今天下午三点开会。" {
		t.Fatalf("dres.Segments = %+v", dres.Segments)
	}
}

func TestHTTPStreamDeltaOnlyAndJSONFallbackAndErrorEvent(t *testing.T) {
	// 1. Delta-only SSE + [DONE]
	srvDelta := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"type\":\"transcript.text.delta\",\"delta\":\"Hello \"}\n\n")
		fmt.Fprint(w, "data: {\"type\":\"transcript.text.delta\",\"delta\":\"world\"}\n\n")
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer srvDelta.Close()

	c1, err := New(asr.Config{Endpoint: srvDelta.URL + "/v1/audio/transcriptions", Model: "gpt-4o-mini-transcribe", Key: "k", HTTPClient: srvDelta.Client()})
	if err != nil {
		t.Fatal(err)
	}
	c1.ResponseStream = true
	r1, err := c1.Transcribe(context.Background(), asr.FileRequest{Audio: asr.Silence(time.Second)})
	if err != nil || r1.Text != "Hello world" {
		t.Fatalf("delta-only SSE = (%+v, %v), want Hello world", r1, err)
	}

	// 2. Server ignores stream=true and replies standard JSON -> seamless compatibility.
	srvJSON := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"text":"plain json ok"}`)
	}))
	defer srvJSON.Close()

	c2, err := New(asr.Config{Endpoint: srvJSON.URL + "/v1/audio/transcriptions", Model: "gpt-4o-mini-transcribe", Key: "k", HTTPClient: srvJSON.Client()})
	if err != nil {
		t.Fatal(err)
	}
	c2.ResponseStream = true
	r2, err := c2.Transcribe(context.Background(), asr.FileRequest{Audio: asr.Silence(time.Second)})
	if err != nil || r2.Text != "plain json ok" {
		t.Fatalf("json-ignore-stream = (%+v, %v), want plain json ok", r2, err)
	}

	// 3. SSE error event surfaces real error (never swallowed).
	srvErr := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"type\":\"error\",\"error\":{\"code\":\"server_error\",\"message\":\"upstream decoder overloaded\"}}\n\n")
	}))
	defer srvErr.Close()

	c3, err := New(asr.Config{Endpoint: srvErr.URL + "/v1/audio/transcriptions", Model: "gpt-4o-mini-transcribe", Key: "k", HTTPClient: srvErr.Client()})
	if err != nil {
		t.Fatal(err)
	}
	c3.ResponseStream = true
	c3.Sleep = func(time.Duration) {}
	if _, err := c3.Transcribe(context.Background(), asr.FileRequest{Audio: asr.Silence(time.Second)}); err == nil || !strings.Contains(err.Error(), "upstream decoder overloaded") {
		t.Fatalf("expected SSE error event to fail with message, got %v", err)
	}
}

func TestHTTPStreamUnsupportedParameterFallsBackAndCachesButNeverSwallowsAuth(t *testing.T) {
	var streamCalls, nonStreamCalls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = r.ParseMultipartForm(4 << 20)
		if r.FormValue("stream") == "true" {
			streamCalls.Add(1)
			w.WriteHeader(http.StatusBadRequest)
			fmt.Fprint(w, `{"error":{"message":"Unsupported parameter: 'stream' is not supported for this model"}}`)
			return
		}
		nonStreamCalls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"text":"fallback ok"}`)
	}))
	defer srv.Close()

	ep := srv.URL + "/v1/audio/transcriptions"
	ClearHTTPStreamCacheForTests(ep, "custom-asr-1")
	defer ClearHTTPStreamCacheForTests(ep, "custom-asr-1")

	c, err := New(asr.Config{Endpoint: ep, Model: "custom-asr-1", Key: "k", HTTPClient: srv.Client()})
	if err != nil {
		t.Fatal(err)
	}
	c.ResponseStream = true
	c.Sleep = func(time.Duration) {}

	// First call: tries stream=true -> 400 unsupported -> caches and retries without stream.
	r1, err := c.Transcribe(context.Background(), asr.FileRequest{Audio: asr.Silence(time.Second)})
	if err != nil || r1.Text != "fallback ok" {
		t.Fatalf("first call = (%+v, %v)", r1, err)
	}
	// Second call: skips stream=true immediately due to cache.
	r2, err := c.Transcribe(context.Background(), asr.FileRequest{Audio: asr.Silence(time.Second)})
	if err != nil || r2.Text != "fallback ok" {
		t.Fatalf("second call = (%+v, %v)", r2, err)
	}
	if streamCalls.Load() != 1 || nonStreamCalls.Load() != 2 {
		t.Fatalf("calls stream=%d nonStream=%d, want 1 and 2", streamCalls.Load(), nonStreamCalls.Load())
	}

	// Auth error (401) must NEVER trigger fallback retry or cache entry.
	var authAttempts atomic.Int32
	srvAuth := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		authAttempts.Add(1)
		w.WriteHeader(http.StatusUnauthorized)
		fmt.Fprint(w, `{"error":{"message":"invalid api key"}}`)
	}))
	defer srvAuth.Close()

	cAuth, err := New(asr.Config{Endpoint: srvAuth.URL + "/v1/audio/transcriptions", Model: "moss-transcribe-diarize-pro", Key: "bad", HTTPClient: srvAuth.Client()})
	if err != nil {
		t.Fatal(err)
	}
	cAuth.ResponseStream = true
	cAuth.Sleep = func(time.Duration) {}
	if _, err := cAuth.Transcribe(context.Background(), asr.FileRequest{Audio: asr.Silence(time.Second)}); err == nil {
		t.Fatalf("expected 401 error")
	}
	if authAttempts.Load() != 1 {
		t.Fatalf("401 auth attempts = %d, want 1", authAttempts.Load())
	}
}

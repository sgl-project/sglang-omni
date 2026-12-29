package openai

import (
	"context"
	"encoding/json"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/coder/websocket"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/asrtest"
)

func TestRealtimeHandshakeRefused(t *testing.T) {
	for _, tc := range []struct {
		model, code string
		status      int
		kind        asr.Kind
		retry       bool
	}{
		{LiveModel, "invalid_api_key", 401, asr.KindAuth, false},
		{LiveModel, "rate_limit_exceeded", 429, asr.KindQuota, true},
		{LiveModel, "insufficient_quota", 429, asr.KindQuota, false},
		{DefaultModel, "private-code", 403, asr.KindAuth, false},
		{DefaultModel, "server_error", 503, asr.KindServer, true},
	} {
		t.Run(tc.model+"/"+tc.code, func(t *testing.T) {
			c, err := New(asr.Config{Model: tc.model, Key: "test-key"})
			if err != nil {
				t.Fatal(err)
			}
			body := `{"error":{"code":"` + tc.code + `","message":"private text test-key"}}`
			c.realtimeEndpoint = asrtest.RefuseServer(t, tc.status, body)
			_, err = c.Open(t.Context(), asr.StreamRequest{})
			var e *asr.Error
			if !errors.As(err, &e) || e.Kind != tc.kind || e.Status != tc.status || e.Retryable != tc.retry {
				t.Fatalf("want %s, status %d, retry %t, got %#v", tc.kind, tc.status, tc.retry, err)
			}
			if strings.Contains(err.Error(), "private") || strings.Contains(err.Error(), c.key) {
				t.Error("handshake error exposed the refusal body")
			}
		})
	}
}

func TestRealtimeServiceRejection(t *testing.T) {
	for _, tc := range []struct {
		event string
		kind  asr.Kind
	}{
		{`{"type":"error","error":{"code":"invalid_api_key","message":"private text"}}`, asr.KindAuth},
		{`{"type":"conversation.item.input_audio_transcription.failed","error":{"code":"insufficient_quota","message":"private text"}}`, asr.KindQuota},
	} {
		t.Run(string(tc.kind), func(t *testing.T) {
			srv := newTestWSServer(t, func(ctx context.Context, conn *websocket.Conn) {
				if _, _, err := conn.Read(ctx); err == nil {
					_ = conn.Write(ctx, websocket.MessageText, []byte(tc.event))
					drainUntilClose(ctx, conn)
				}
			})
			stream, _ := openTestStream(t, srv, time.Second)
			finals, errs := collectTerminals(stream)
			if len(finals) != 0 || len(errs) != 1 || asr.KindOf(errs[0]) != tc.kind || strings.Contains(errs[0].Error(), "private") {
				t.Fatalf("want one redacted %s error, got finals=%v errors=%v", tc.kind, finals, errs)
			}
		})
	}
}

func TestRealtimeTranscriptionStreamsPartialsAndFinishesFast(t *testing.T) {
	var gotAuth, gotBeta, gotPath, gotQuery string
	var gotUpdate map[string]any
	var appendedCount int
	var committed bool

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		gotBeta = r.Header.Get("OpenAI-Beta")
		gotPath = r.URL.Path
		gotQuery = r.URL.RawQuery
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close(websocket.StatusNormalClosure, "ok")

		ctx := r.Context()
		_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"session.created"}`))

		for {
			_, data, err := conn.Read(ctx)
			if err != nil {
				return
			}
			var msg map[string]any
			if err := json.Unmarshal(data, &msg); err != nil {
				continue
			}
			switch msg["type"] {
			case "session.update":
				gotUpdate = msg
			case "input_audio_buffer.append":
				appendedCount++
				if appendedCount == 1 {
					_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"input_audio_buffer.committed","item_id":"item_1"}`))
					_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.delta","item_id":"item_1","delta":"Hello"}`))
					_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.completed","item_id":"item_1","transcript":"Hello world."}`))
				}
			case "input_audio_buffer.commit":
				committed = true
				_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"input_audio_buffer.committed","item_id":"item_2"}`))
				_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.completed","item_id":"item_2","transcript":"This is fast."}`))
				return
			}
		}
	}))
	defer srv.Close()

	client, err := New(asr.Config{
		Endpoint:   srv.URL + "/v1/audio/transcriptions",
		Model:      "gpt-4o-mini-transcribe",
		Key:        "sk-test-key",
		HTTPClient: srv.Client(),
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	client.realtimeEndpoint = "ws" + strings.TrimPrefix(srv.URL, "http") + "/v1/realtime?intent=transcription"
	if !client.Caps().Stream {
		t.Fatalf("expected Stream capability when realtimeEndpoint is configured")
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	stream, err := client.Open(ctx, asr.StreamRequest{
		SampleRate: 16000,
		Lang:       "en",
		Hints:      []string{"Voxt"},
	})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer stream.Close()

	// Send first 200ms chunk and wait deterministically for the server VAD turn to commit & emit piece.
	chunk := make([]byte, 16000*2/5)
	if err := stream.Send(chunk); err != nil {
		t.Fatalf("Send 1: %v", err)
	}
	var gotPartial, gotFinal string
	sentSecond := false
	for ev := range stream.Events() {
		switch ev.Kind {
		case asr.EventPartial:
			gotPartial = ev.Text
		case asr.EventPiece:
			if !sentSecond {
				sentSecond = true
				// First VAD turn completed; now send trailing audio and Finish.
				if err := stream.Send(chunk); err != nil {
					t.Fatalf("Send 2: %v", err)
				}
				if err := stream.Finish(); err != nil {
					t.Fatalf("Finish: %v", err)
				}
			}
		case asr.EventFinal:
			gotFinal = ev.Result.Text
		case asr.EventError:
			t.Fatalf("unexpected error event: %v", ev.Err)
		}
	}

	if gotAuth != "Bearer sk-test-key" || gotBeta != "" || gotPath != "/v1/realtime" || gotQuery != "intent=transcription" {
		t.Fatalf("unexpected handshake: auth=%q beta=%q path=%q query=%q", gotAuth, gotBeta, gotPath, gotQuery)
	}
	if gotUpdate == nil || !committed || appendedCount != 2 {
		t.Fatalf("expected update+2 appends+commit, got update=%v appends=%d committed=%v", gotUpdate != nil, appendedCount, committed)
	}
	if !strings.Contains(gotPartial, "Hello") {
		t.Fatalf("expected partial transcript, got %q", gotPartial)
	}
	if gotFinal != "Hello world. This is fast." {
		t.Fatalf("unexpected final transcript: %q", gotFinal)
	}
}

// heldConn delays the return of a write until the test lets it go; the bytes are already on their way.
type heldConn struct {
	net.Conn
	hold *atomic.Pointer[chan struct{}]
}

func (c heldConn) Write(b []byte) (int, error) {
	ch := c.hold.Load()
	n, err := c.Conn.Write(b)
	if ch != nil {
		<-*ch
	}
	return n, err
}

// The server answers the commit before Finish's write returns: the final transcript still comes, at once.
func TestRealtimeAnswerDuringTheCommitWriteEndsTheStream(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close(websocket.StatusNormalClosure, "ok")
		for {
			_, data, err := conn.Read(r.Context())
			if err != nil {
				return
			}
			if strings.Contains(string(data), "input_audio_buffer.commit") {
				_ = conn.Write(r.Context(), websocket.MessageText, []byte(`{"type":"input_audio_buffer.committed","item_id":"item_1"}`))
				_ = conn.Write(r.Context(), websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.completed","item_id":"item_1","transcript":"This is fast."}`))
				return
			}
		}
	}))
	defer srv.Close()

	// Open's own client drops a custom DialContext, so the stream is built here.
	var hold atomic.Pointer[chan struct{}]
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	conn, _, err := websocket.Dial(ctx, "ws"+strings.TrimPrefix(srv.URL, "http"), &websocket.DialOptions{
		HTTPClient: &http.Client{Transport: &http.Transport{DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
			c, err := (&net.Dialer{}).DialContext(ctx, network, addr)
			return heldConn{c, &hold}, err
		}}},
	})
	if err != nil {
		t.Fatalf("Dial: %v", err)
	}
	stream := &realtimeStream{
		conn:      conn,
		inRate:    16000,
		events:    make(chan asr.Event, 32),
		done:      make(chan struct{}),
		completed: make(map[string]string),
		deltas:    make(map[string]string),
	}
	go stream.readLoop(ctx)
	defer stream.Close()
	if err := stream.Send(make([]byte, 16000*2/5)); err != nil {
		t.Fatalf("Send: %v", err)
	}

	release := make(chan struct{})
	hold.Store(&release)
	finished := make(chan error, 1)
	go func() { finished <- stream.Finish() }()
	var gotFinal string
	for ev := range stream.Events() {
		switch ev.Kind {
		case asr.EventPiece: // the answer is in; only now does the commit's write return
			hold.Store(nil)
			close(release)
		case asr.EventFinal:
			gotFinal = ev.Result.Text
		}
	}
	if err := <-finished; err != nil {
		t.Fatalf("Finish: %v", err)
	}
	if gotFinal != "This is fast." {
		t.Fatalf("final transcript: %q", gotFinal)
	}
}

func TestResamplePCM1616kTo24kLength(t *testing.T) {
	in := make([]byte, 1600*2) // 100 ms @ 16 kHz
	out := resamplePCM16(in, 16000, 24000)
	if len(out) != 2400*2 {
		t.Fatalf("expected 4800 bytes (100 ms @ 24 kHz), got %d", len(out))
	}
}

func TestRealtimeFinishDoesNotDropTrailingCommitWhenEarlierTurnCompletes(t *testing.T) {
	turn1Committed := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close(websocket.StatusNormalClosure, "ok")

		ctx := r.Context()
		_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"session.created"}`))
		appends := 0
		for {
			_, data, err := conn.Read(ctx)
			if err != nil {
				return
			}
			var msg map[string]any
			if err := json.Unmarshal(data, &msg); err != nil {
				continue
			}
			switch msg["type"] {
			case "input_audio_buffer.append":
				appends++
				if appends == 1 {
					// Server VAD commits turn 1, and streams a partial so the client deterministically
					// observes item_1 committed before Finish sends the commit for turn 2.
					_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"input_audio_buffer.committed","item_id":"item_1"}`))
					_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.delta","item_id":"item_1","delta":"First"}`))
					close(turn1Committed)
				}
			case "input_audio_buffer.commit":
				// Simulate race: item_1 completes BEFORE item_2's committed event arrives!
				_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.completed","item_id":"item_1","transcript":"First part."}`))
				_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"input_audio_buffer.committed","item_id":"item_2"}`))
				_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.completed","item_id":"item_2","transcript":"Second part."}`))
				_, _, _ = conn.Read(ctx)
				return
			}
		}
	}))
	defer srv.Close()

	client, err := New(asr.Config{
		Endpoint:   srv.URL + "/v1/audio/transcriptions",
		Model:      "gpt-4o-mini-transcribe",
		Key:        "sk-test-key",
		HTTPClient: srv.Client(),
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	client.realtimeEndpoint = "ws" + strings.TrimPrefix(srv.URL, "http") + "/v1/realtime?intent=transcription"

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	stream, err := client.Open(ctx, asr.StreamRequest{SampleRate: 16000, Lang: "en"})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer stream.Close()

	chunk := make([]byte, 16000*2/5)
	if err := stream.Send(chunk); err != nil {
		t.Fatalf("Send 1: %v", err)
	}
	<-turn1Committed
	// Wait until readLoop has processed item_1's committed + delta events before Finish sends commit #2.
	for ev := range stream.Events() {
		if ev.Kind == asr.EventPartial {
			break
		}
		if ev.Kind == asr.EventError {
			t.Fatalf("unexpected error before turn 2: %v", ev.Err)
		}
	}
	if err := stream.Send(chunk); err != nil {
		t.Fatalf("Send 2: %v", err)
	}
	if err := stream.Finish(); err != nil {
		t.Fatalf("Finish: %v", err)
	}

	var gotFinal string
	for ev := range stream.Events() {
		if ev.Kind == asr.EventFinal {
			gotFinal = ev.Result.Text
		} else if ev.Kind == asr.EventError {
			t.Fatalf("unexpected error: %v", ev.Err)
		}
	}
	if gotFinal != "First part. Second part." {
		t.Fatalf("expected both turns preserved across commit race, got %q", gotFinal)
	}
}

func TestRealtimeOpenUsesWSClientStrippingClientTimeout(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close(websocket.StatusNormalClosure, "ok")
		_, _, _ = conn.Read(r.Context())
	}))
	defer srv.Close()

	// An HTTP client with a non-zero Client.Timeout (common on shared app clients)
	// kills/aborts WebSocket handshakes and streams unless wrapped with asr.WSClient(c.http).
	timedClient := &http.Client{Timeout: time.Nanosecond}
	client, err := New(asr.Config{
		Endpoint:   srv.URL + "/v1/audio/transcriptions",
		Model:      "gpt-4o-mini-transcribe",
		Key:        "sk-test-key",
		HTTPClient: timedClient,
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	client.realtimeEndpoint = "ws" + strings.TrimPrefix(srv.URL, "http") + "/v1/realtime?intent=transcription"

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	stream, err := client.Open(ctx, asr.StreamRequest{SampleRate: 16000})
	if err != nil {
		t.Fatalf("Open with Client.Timeout failed (missing asr.WSClient?): %v", err)
	}
	stream.Close()
}

// TestStreamOptionRequestShape drives the same route decision a session
// makes and asserts the request on the wire, without using the real API.
func TestStreamOptionRequestShape(t *testing.T) {
	var uploads, realtimeDials atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Upgrade") != "" {
			realtimeDials.Add(1)
			conn, err := websocket.Accept(w, r, nil)
			if err != nil {
				return
			}
			defer conn.Close(websocket.StatusNormalClosure, "ok")
			_, _, _ = conn.Read(r.Context()) // session.update
			return
		}
		uploads.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"text":"uploaded"}`))
	}))
	defer srv.Close()

	on, off := true, false
	for _, tc := range []struct {
		name       string
		choice     *bool
		wantStream bool
	}{
		{"old configuration keeps realtime", nil, true},
		{"streaming on", &on, true},
		{"streaming off", &off, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			client, err := New(asr.Config{
				Endpoint:   srv.URL + "/v1/audio/transcriptions",
				Key:        "sk-test-key",
				Stream:     tc.choice,
				HTTPClient: srv.Client(),
			})
			if err != nil {
				t.Fatal(err)
			}
			client.realtimeEndpoint = "ws" + strings.TrimPrefix(srv.URL, "http") + "/v1/realtime?intent=transcription"
			beforeUploads, beforeDials := uploads.Load(), realtimeDials.Load()
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			if tc.wantStream {
				if !client.Caps().Stream {
					t.Fatal("streaming choice did not expose Stream capability")
				}
				stream, err := client.Open(ctx, asr.StreamRequest{SampleRate: asr.SampleRate})
				if err != nil {
					t.Fatal(err)
				}
				stream.Close()
			} else {
				if client.Caps().Stream {
					t.Fatal("non-streaming choice still exposes Stream capability")
				}
				if _, err := asr.Recognize(ctx, client, asr.Silence(100*time.Millisecond), "", nil, "", asr.Feed{}); err != nil {
					t.Fatal(err)
				}
			}
			gotUploads, gotDials := uploads.Load()-beforeUploads, realtimeDials.Load()-beforeDials
			if tc.wantStream && (gotDials != 1 || gotUploads != 0) {
				t.Fatalf("streaming choice sent %d realtime dials and %d uploads", gotDials, gotUploads)
			}
			if !tc.wantStream && (gotDials != 0 || gotUploads != 1) {
				t.Fatalf("non-streaming choice sent %d realtime dials and %d uploads", gotDials, gotUploads)
			}
		})
	}
}

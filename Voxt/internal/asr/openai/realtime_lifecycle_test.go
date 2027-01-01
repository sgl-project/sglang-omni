package openai

import (
	"context"
	"encoding/json"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/coder/websocket"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

func newTestRealtimeClient(t *testing.T, srv *httptest.Server, finishWait time.Duration) *Client {
	t.Helper()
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
	client.realtimeFinishWait = finishWait
	return client
}

func newTestWSServer(t *testing.T, fn func(ctx context.Context, conn *websocket.Conn)) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer conn.CloseNow()
		fn(r.Context(), conn)
	}))
	t.Cleanup(srv.Close)
	return srv
}

func openTestStream(t *testing.T, srv *httptest.Server, finishWait time.Duration) (asr.Stream, context.CancelFunc) {
	t.Helper()
	client := newTestRealtimeClient(t, srv, finishWait)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	stream, err := client.Open(ctx, asr.StreamRequest{SampleRate: 16000, Lang: "en"})
	if err != nil {
		cancel()
		t.Fatalf("Open: %v", err)
	}
	t.Cleanup(func() {
		stream.Close()
		cancel()
	})
	return stream, cancel
}

func waitUntil(t *testing.T, timeout time.Duration, desc string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", desc)
		}
		runtime.Gosched()
	}
}

func drainUntilClose(ctx context.Context, conn *websocket.Conn) {
	for {
		if _, _, err := conn.Read(ctx); err != nil {
			return
		}
	}
}

func collectTerminals(stream asr.Stream) (finals []string, errs []error) {
	for ev := range stream.Events() {
		switch ev.Kind {
		case asr.EventFinal:
			finals = append(finals, ev.Result.Text)
		case asr.EventError:
			errs = append(errs, ev.Err)
		}
	}
	return finals, errs
}

func waitForEventKind(t *testing.T, stream asr.Stream, want asr.EventKind) {
	t.Helper()
	for ev := range stream.Events() {
		if ev.Kind == want {
			return
		}
		if ev.Kind == asr.EventError {
			t.Fatalf("unexpected error while waiting for %v: %v", want, ev.Err)
		}
	}
	t.Fatalf("stream closed before receiving %v", want)
}

func mustSend(t *testing.T, stream asr.Stream, pcm []byte) {
	t.Helper()
	if err := stream.Send(pcm); err != nil {
		t.Fatalf("Send: %v", err)
	}
}

func mustFinish(t *testing.T, stream asr.Stream) {
	t.Helper()
	if err := stream.Finish(); err != nil {
		t.Fatalf("Finish: %v", err)
	}
}

func TestRealtimeFastPathFinishRacingServerCloseDoesNotPanicOrRace(t *testing.T) {
	srv := newTestWSServer(t, func(ctx context.Context, conn *websocket.Conn) {
		for {
			_, data, err := conn.Read(ctx)
			if err != nil {
				return
			}
			if strings.Contains(string(data), "input_audio_buffer.append") {
				_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"input_audio_buffer.committed","item_id":"item_1"}`))
				_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.completed","item_id":"item_1","transcript":"Hello."}`))
				_ = conn.Close(websocket.StatusNormalClosure, "bye")
				return
			}
		}
	})
	client := newTestRealtimeClient(t, srv, 0)
	chunk := make([]byte, 16000*2/5)
	for i := 0; i < 30; i++ {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		stream, err := client.Open(ctx, asr.StreamRequest{SampleRate: 16000, Lang: "en"})
		if err != nil {
			cancel()
			t.Fatalf("iter %d Open: %v", i, err)
		}
		mustSend(t, stream, chunk)
		var finals []string
		var errs []error
		calledFinish := false
		for ev := range stream.Events() {
			switch ev.Kind {
			case asr.EventPiece:
				if !calledFinish {
					calledFinish = true
					_ = stream.Finish()
				}
			case asr.EventFinal:
				finals = append(finals, ev.Result.Text)
			case asr.EventError:
				errs = append(errs, ev.Err)
			}
		}
		stream.Close()
		cancel()
		if len(finals)+len(errs) != 1 {
			t.Fatalf("iter %d expected exactly 1 terminal event, got finals=%v errs=%v", i, finals, errs)
		}
		if len(finals) == 1 && finals[0] != "Hello." {
			t.Fatalf("iter %d unexpected final text %q", i, finals[0])
		}
	}
}

func TestRealtimeFinishTimeoutClassificationAndSingleFinal(t *testing.T) {
	chunk := make([]byte, 16000*2/5)

	t.Run("timeout with prior text delivers EventFinal", func(t *testing.T) {
		srv := newTestWSServer(t, func(ctx context.Context, conn *websocket.Conn) {
			appends := 0
			for {
				_, data, err := conn.Read(ctx)
				if err != nil {
					return
				}
				var msg map[string]any
				if json.Unmarshal(data, &msg) != nil {
					continue
				}
				switch msg["type"] {
				case "input_audio_buffer.append":
					appends++
					if appends == 1 {
						_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"input_audio_buffer.committed","item_id":"item_1"}`))
						_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.delta","item_id":"item_1","delta":"Earlier draft"}`))
					}
				case "input_audio_buffer.commit":
					drainUntilClose(ctx, conn)
					return
				}
			}
		})
		stream, _ := openTestStream(t, srv, 20*time.Millisecond)
		mustSend(t, stream, chunk)
		waitForEventKind(t, stream, asr.EventPartial)
		mustSend(t, stream, chunk)
		mustFinish(t, stream)

		finals, errs := collectTerminals(stream)
		if len(errs) != 0 || len(finals) != 1 || finals[0] != "Earlier draft" {
			t.Fatalf("expected single EventFinal %q, got finals=%v errs=%v", "Earlier draft", finals, errs)
		}
	})

	t.Run("stalled commit with no text emits retryable KindNetwork error", func(t *testing.T) {
		srv := newTestWSServer(t, drainUntilClose)
		stream, _ := openTestStream(t, srv, 20*time.Millisecond)
		mustSend(t, stream, chunk)
		mustFinish(t, stream)

		finals, errs := collectTerminals(stream)
		var asrErr *asr.Error
		if len(finals) != 0 || len(errs) != 1 || !errors.As(errs[0], &asrErr) || asrErr.Kind != asr.KindNetwork || !asrErr.Retryable {
			t.Fatalf("expected single retryable KindNetwork error, got finals=%v errs=%v", finals, errs)
		}
	})

	t.Run("confirmed short silence emits empty EventFinal", func(t *testing.T) {
		srv := newTestWSServer(t, drainUntilClose)
		stream, _ := openTestStream(t, srv, 15*time.Millisecond)
		mustSend(t, stream, make([]byte, 16000*2/50))
		mustFinish(t, stream)

		finals, errs := collectTerminals(stream)
		if len(errs) != 0 || len(finals) != 1 || finals[0] != "" {
			t.Fatalf("expected single empty EventFinal, got finals=%v errs=%v", finals, errs)
		}
	})

	t.Run("reverse-order all-empty completions emit empty EventFinal on timeout", func(t *testing.T) {
		srv := newTestWSServer(t, func(ctx context.Context, conn *websocket.Conn) {
			appends := 0
			for {
				_, data, err := conn.Read(ctx)
				if err != nil {
					return
				}
				var msg map[string]any
				if json.Unmarshal(data, &msg) != nil {
					continue
				}
				switch msg["type"] {
				case "input_audio_buffer.append":
					appends++
					if appends == 1 {
						_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"input_audio_buffer.committed","item_id":"item_1"}`))
						_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.delta","item_id":"item_1","delta":"Draft"}`))
					}
				case "input_audio_buffer.commit":
					_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"input_audio_buffer.committed","item_id":"item_2"}`))
					_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.completed","item_id":"item_2","transcript":""}`))
					_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.completed","item_id":"item_1","transcript":""}`))
					drainUntilClose(ctx, conn)
					return
				}
			}
		})
		stream, _ := openTestStream(t, srv, 20*time.Millisecond)
		mustSend(t, stream, chunk)
		waitForEventKind(t, stream, asr.EventPartial)
		mustSend(t, stream, chunk)
		mustFinish(t, stream)

		finals, errs := collectTerminals(stream)
		if len(errs) != 0 || len(finals) != 1 || finals[0] != "" {
			t.Fatalf("expected single empty EventFinal, got finals=%v errs=%v", finals, errs)
		}
	})

	t.Run("competing timeout and completion still emit exactly one final", func(t *testing.T) {
		srv := newTestWSServer(t, func(ctx context.Context, conn *websocket.Conn) {
			appends := 0
			for {
				_, data, err := conn.Read(ctx)
				if err != nil {
					return
				}
				var msg map[string]any
				if json.Unmarshal(data, &msg) != nil {
					continue
				}
				switch msg["type"] {
				case "input_audio_buffer.append":
					appends++
					if appends == 1 {
						_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"input_audio_buffer.committed","item_id":"item_1"}`))
						_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.delta","item_id":"item_1","delta":"Hello"}`))
					}
				case "input_audio_buffer.commit":
					wait := time.NewTimer(10 * time.Millisecond)
					select {
					case <-wait.C:
					case <-ctx.Done():
						wait.Stop()
						return
					}
					_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"input_audio_buffer.committed","item_id":"item_2"}`))
					_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.completed","item_id":"item_1","transcript":"Hello"}`))
					_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.completed","item_id":"item_2","transcript":"world."}`))
					return
				}
			}
		})
		client := newTestRealtimeClient(t, srv, 10*time.Millisecond)
		for i := 0; i < 15; i++ {
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			stream, err := client.Open(ctx, asr.StreamRequest{SampleRate: 16000, Lang: "en"})
			if err != nil {
				cancel()
				t.Fatalf("iter %d Open: %v", i, err)
			}
			mustSend(t, stream, chunk)
			waitForEventKind(t, stream, asr.EventPartial)
			mustSend(t, stream, chunk)
			mustFinish(t, stream)
			finals, errs := collectTerminals(stream)
			stream.Close()
			cancel()
			if len(errs) != 0 || len(finals) != 1 || !strings.HasPrefix(finals[0], "Hello") {
				t.Fatalf("iter %d expected single EventFinal starting with Hello, got finals=%v errs=%v", i, finals, errs)
			}
		}
	})
}

func TestRealtimeSaturatedEventsChannelReservesSlotForTerminal(t *testing.T) {
	chunk := make([]byte, 16000*2/5)

	t.Run("fast path Finish before draining saturated buffer", func(t *testing.T) {
		srv := newTestWSServer(t, func(ctx context.Context, conn *websocket.Conn) {
			for {
				_, data, err := conn.Read(ctx)
				if err != nil {
					return
				}
				if strings.Contains(string(data), "input_audio_buffer.append") {
					_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"input_audio_buffer.committed","item_id":"item_1"}`))
					for i := 0; i < 40; i++ {
						_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.delta","item_id":"item_1","delta":"a"}`))
					}
					_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.completed","item_id":"item_1","transcript":"Final after flood."}`))
					for {
						_, data, err := conn.Read(ctx)
						if err != nil {
							return
						}
						if strings.Contains(string(data), `"type":"input_audio_buffer.commit"`) {
							_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"error","error":{"code":"input_audio_buffer_commit_empty","message":"commit empty"}}`))
						}
					}
				}
			}
		})
		stream, _ := openTestStream(t, srv, 0)
		mustSend(t, stream, chunk)
		rs := stream.(*realtimeStream)
		waitUntil(t, 2*time.Second, "advisory buffer full and item_1 completed", func() bool {
			return rs.Salvage() == "Final after flood." && len(rs.events) == cap(rs.events)-1
		})

		mustFinish(t, stream)
		select {
		case <-rs.done:
		case <-time.After(2 * time.Second):
			t.Fatalf("readLoop blocked instead of enqueuing EventFinal in reserved slot")
		}
		finals, errs := collectTerminals(stream)
		if len(errs) != 0 || len(finals) != 1 || finals[0] != "Final after flood." {
			t.Fatalf("expected single EventFinal %q, got finals=%v errs=%v", "Final after flood.", finals, errs)
		}
	})

	t.Run("parent cancel with full buffer exits immediately and delivers KindCancelled", func(t *testing.T) {
		srv := newTestWSServer(t, func(ctx context.Context, conn *websocket.Conn) {
			for {
				_, data, err := conn.Read(ctx)
				if err != nil {
					return
				}
				if strings.Contains(string(data), "input_audio_buffer.append") {
					_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"input_audio_buffer.committed","item_id":"item_1"}`))
					for i := 0; i < 40; i++ {
						_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.delta","item_id":"item_1","delta":"b"}`))
					}
					drainUntilClose(ctx, conn)
					return
				}
			}
		})
		client := newTestRealtimeClient(t, srv, 0)
		ctx, cancel := context.WithCancel(context.Background())
		stream, err := client.Open(ctx, asr.StreamRequest{SampleRate: 16000, Lang: "en"})
		if err != nil {
			cancel()
			t.Fatalf("Open: %v", err)
		}
		defer stream.Close()

		mustSend(t, stream, chunk)
		rs := stream.(*realtimeStream)
		waitUntil(t, 2*time.Second, "advisory buffer full", func() bool {
			return len(rs.events) == cap(rs.events)-1
		})

		cancel()
		select {
		case <-rs.done:
		case <-time.After(2 * time.Second):
			t.Fatalf("readLoop hung on parent cancel with saturated advisory buffer")
		}
		finals, errs := collectTerminals(stream)
		if len(finals) != 0 || len(errs) != 1 || asr.KindOf(errs[0]) != asr.KindCancelled {
			t.Fatalf("expected single KindCancelled error, got finals=%v errs=%v", finals, errs)
		}
	})
}

func TestRealtimeCloseAbandonsDuringFinishAndConcurrentClose(t *testing.T) {
	commitSeen := make(chan struct{})
	srv := newTestWSServer(t, func(ctx context.Context, conn *websocket.Conn) {
		appends := 0
		for {
			_, data, err := conn.Read(ctx)
			if err != nil {
				return
			}
			var msg map[string]any
			if json.Unmarshal(data, &msg) != nil {
				continue
			}
			switch msg["type"] {
			case "input_audio_buffer.append":
				appends++
				if appends == 1 {
					_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"input_audio_buffer.committed","item_id":"item_1"}`))
					_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.completed","item_id":"item_1","transcript":"Earlier turn."}`))
				}
			case "input_audio_buffer.commit":
				close(commitSeen)
				drainUntilClose(ctx, conn)
				return
			}
		}
	})

	stream, _ := openTestStream(t, srv, 5*time.Second)
	chunk := make([]byte, 16000*2/5)
	mustSend(t, stream, chunk)
	waitForEventKind(t, stream, asr.EventPiece)
	mustSend(t, stream, chunk)
	mustFinish(t, stream)
	select {
	case <-commitSeen:
	case <-time.After(2 * time.Second):
		t.Fatalf("timed out waiting for server to see input_audio_buffer.commit")
	}

	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			stream.Close()
		}()
	}
	closeDone := make(chan struct{})
	go func() {
		wg.Wait()
		close(closeDone)
	}()
	select {
	case <-closeDone:
	case <-time.After(2 * time.Second):
		t.Fatalf("concurrent Close hung while abandoning stalled Finish")
	}
	finals, _ := collectTerminals(stream)
	if len(finals) != 0 {
		t.Fatalf("Close must abandon stream without emitting late EventFinal, got %v", finals)
	}
}

func TestRealtimeProtocolErrorsOutOfOrderAndTimerCleanup(t *testing.T) {
	chunk := make([]byte, 16000*2/5)

	t.Run("abrupt drop during Finish emits KindNetwork and preserves Salvage", func(t *testing.T) {
		srv := newTestWSServer(t, func(ctx context.Context, conn *websocket.Conn) {
			appends := 0
			for {
				_, data, err := conn.Read(ctx)
				if err != nil {
					return
				}
				var msg map[string]any
				if json.Unmarshal(data, &msg) != nil {
					continue
				}
				switch msg["type"] {
				case "input_audio_buffer.append":
					appends++
					if appends == 1 {
						_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"input_audio_buffer.committed","item_id":"item_1"}`))
						_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.completed","item_id":"item_1","transcript":"First half."}`))
					}
				case "input_audio_buffer.commit":
					_ = conn.CloseNow()
					return
				}
			}
		})
		stream, _ := openTestStream(t, srv, 0)
		mustSend(t, stream, chunk)
		waitForEventKind(t, stream, asr.EventPiece)
		mustSend(t, stream, chunk)
		mustFinish(t, stream)

		finals, errs := collectTerminals(stream)
		if len(finals) != 0 || len(errs) != 1 || asr.KindOf(errs[0]) != asr.KindNetwork {
			t.Fatalf("expected single KindNetwork error, got finals=%v errs=%v", finals, errs)
		}
		if got := stream.(asr.Salvager).Salvage(); got != "First half." {
			t.Fatalf("expected prior text preserved via Salvage(), got %q", got)
		}
	})

	t.Run("transcription failed event emits EventError immediately", func(t *testing.T) {
		srv := newTestWSServer(t, func(ctx context.Context, conn *websocket.Conn) {
			for {
				_, data, err := conn.Read(ctx)
				if err != nil {
					return
				}
				if strings.Contains(string(data), "input_audio_buffer.commit") {
					_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"input_audio_buffer.committed","item_id":"item_1"}`))
					_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.failed","item_id":"item_1","error":{"code":"server_error","message":"boom"}}`))
					drainUntilClose(ctx, conn)
					return
				}
			}
		})
		stream, _ := openTestStream(t, srv, 5*time.Second)
		mustSend(t, stream, chunk)
		mustFinish(t, stream)

		finals, errs := collectTerminals(stream)
		if len(finals) != 0 || len(errs) != 1 || asr.KindOf(errs[0]) != asr.KindProtocol || !strings.Contains(errs[0].Error(), "boom") {
			t.Fatalf("expected single KindProtocol error with boom, got finals=%v errs=%v", finals, errs)
		}
	})

	t.Run("EventPiece stays a stable prefix across out-of-order and empty completions", func(t *testing.T) {
		srv := newTestWSServer(t, func(ctx context.Context, conn *websocket.Conn) {
			appends := 0
			for {
				_, data, err := conn.Read(ctx)
				if err != nil {
					return
				}
				var msg map[string]any
				if json.Unmarshal(data, &msg) != nil {
					continue
				}
				switch msg["type"] {
				case "input_audio_buffer.append":
					appends++
					if appends == 1 {
						_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"input_audio_buffer.committed","item_id":"item_1"}`))
						_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.delta","item_id":"item_1","delta":"Draft"}`))
					}
				case "input_audio_buffer.commit":
					// item_2 completes before item_1 (which completes empty), then item_3 completes last.
					_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"input_audio_buffer.committed","item_id":"item_2"}`))
					_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.completed","item_id":"item_2","transcript":"Hello."}`))
					_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.completed","item_id":"item_1","transcript":""}`))
					_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"input_audio_buffer.committed","item_id":"item_3"}`))
					_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.completed","item_id":"item_3","transcript":"World."}`))
					drainUntilClose(ctx, conn)
					return
				}
			}
		})
		stream, _ := openTestStream(t, srv, 5*time.Second)
		mustSend(t, stream, chunk)
		waitForEventKind(t, stream, asr.EventPartial)
		mustSend(t, stream, chunk)
		mustFinish(t, stream)

		var pieces, finals []string
		var errs []error
		for ev := range stream.Events() {
			switch ev.Kind {
			case asr.EventPiece:
				pieces = append(pieces, ev.Text)
			case asr.EventFinal:
				finals = append(finals, ev.Result.Text)
			case asr.EventError:
				errs = append(errs, ev.Err)
			}
		}
		if len(errs) != 0 || len(finals) != 1 || finals[0] != "Hello. World." {
			t.Fatalf("expected single EventFinal %q, got finals=%v errs=%v", "Hello. World.", finals, errs)
		}
		for _, p := range pieces {
			if !strings.HasPrefix(finals[0], p) {
				t.Fatalf("EventPiece %q is not a prefix of EventFinal %q", p, finals[0])
			}
		}
	})

	t.Run("Finish returning after readLoop exit installs no timer", func(t *testing.T) {
		srv := newTestWSServer(t, func(ctx context.Context, conn *websocket.Conn) {
			for {
				_, data, err := conn.Read(ctx)
				if err != nil {
					return
				}
				if strings.Contains(string(data), "input_audio_buffer.commit") {
					_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"input_audio_buffer.committed","item_id":"item_1"}`))
					_ = conn.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.item.input_audio_transcription.completed","item_id":"item_1","transcript":"Done early."}`))
					drainUntilClose(ctx, conn)
					return
				}
			}
		})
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

		mustSend(t, stream, chunk)
		release := make(chan struct{})
		hold.Store(&release)
		finished := make(chan error, 1)
		go func() { finished <- stream.Finish() }()

		finals, errs := collectTerminals(stream)
		<-stream.done
		hold.Store(nil)
		close(release)
		if err := <-finished; err != nil {
			t.Fatalf("Finish: %v", err)
		}
		if len(errs) != 0 || len(finals) != 1 || finals[0] != "Done early." {
			t.Fatalf("expected single EventFinal %q, got finals=%v errs=%v", "Done early.", finals, errs)
		}
		stream.mu.Lock()
		leaked := stream.finishTimer != nil
		stream.mu.Unlock()
		if leaked {
			t.Fatalf("Finish installed a timer after readLoop had already exited")
		}
	})
}

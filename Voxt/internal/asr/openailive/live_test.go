package openailive_test

import (
	"bytes"
	"context"
	"strings"
	"testing"
	"time"

	"github.com/coder/websocket"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/asrtest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/openailive"
)

const key = "mock-openai-key"

func client(t *testing.T, handle func(*asrtest.Conn)) *openailive.Client {
	t.Helper()
	url := asrtest.WSServer(t, "/v1/realtime", handle)
	c, err := openailive.New(asr.Config{Endpoint: url, Key: key})
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func TestOpenAILiveDictation(t *testing.T) {
	c := client(t, func(ws *asrtest.Conn) {
		if ws.Req.Header.Get("Authorization") != "Bearer "+key || ws.Req.URL.RawQuery != "intent=transcription" {
			t.Error("wrong authorization or URL")
		}
		ws.WriteText(`{"type":"session.created"}`)
		ws.CheckOpenAISetup("A code review", []string{"Voxt"}, []string{"zh", "en", "yue"})
		ws.WriteText(asrtest.OpenAILiveSession)
		var received []byte
		if !ws.ReadOpenAIAudio(func(frame []byte) {
			if len(received) == 0 {
				ws.WriteText(`{"type":"conversation.item.input_audio_transcription.delta","item_id":"a","delta":"你好"}`)
			} else if len(received) == 4 {
				ws.WriteText(`{"type":"conversation.item.input_audio_transcription.delta","item_id":"a","delta":" Vox"}`)
			}
			received = append(received, frame...)
		}) {
			return
		}
		// Signed samples -300, 0, 300, 0 at 16 kHz become -300, -100, 100, 300, 100, 0.
		if !bytes.Equal(received, []byte{212, 254, 156, 255, 100, 0, 44, 1, 100, 0, 0, 0}) {
			t.Errorf("audio: %v", received)
		}
		ws.WriteText(`{"type":"conversation.item.input_audio_transcription.completed","item_id":"a","transcript":"你好，Voxt。"}`)
		ws.WriteText(`{"type":"input_audio_buffer.committed","item_id":"a"}`)
	})
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	st, err := c.Open(ctx, asr.StreamRequest{
		Lang: "zh-Hans", OtherLanguages: []string{"en-US", "zh", "English", "yue", "unknown", ""},
		Hints: []string{"Voxt", "<invalid>", "two\nlines", " "}, Prompt: "A code review",
	})
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	// Feed the next frame only after consuming the preceding preview.
	for _, step := range []struct {
		pcm  []byte
		want string
	}{
		{[]byte{212, 254, 0, 0}, "你好"},
		{[]byte{44, 1, 0, 0}, "你好 Vox"},
	} {
		for _, b := range step.pcm {
			if err := st.Send([]byte{b}); err != nil {
				t.Fatal(err)
			}
		}
		if ev := <-st.Events(); ev.Kind != asr.EventPartial || ev.Text != step.want {
			t.Fatalf("preview: %+v", ev)
		}
	}
	if err := st.Finish(); err != nil {
		t.Fatal(err)
	}
	if err := st.Finish(); asr.KindOf(err) != asr.KindProtocol {
		t.Fatalf("second commit: %v", err)
	}
	if ev := <-st.Events(); ev.Kind != asr.EventFinal || ev.Text != "你好，Voxt。" || ev.Result.Model != openailive.DefaultModel {
		t.Fatalf("final: %+v", ev)
	}
	if _, ok := <-st.Events(); ok {
		t.Fatal("extra event")
	}
}

func TestOpenAILiveLanguageHints(t *testing.T) {
	for _, tc := range []struct {
		name    string
		request asr.StreamRequest
		want    []string
	}{
		{"single", asr.StreamRequest{Lang: "en-US"}, []string{"en"}},
		{"no implicit English", asr.StreamRequest{OtherLanguages: []string{"ja", "zh-Hant"}}, []string{"ja", "zh"}},
		{"detect", asr.StreamRequest{Lang: "unknown", OtherLanguages: []string{"", "unsupported"}}, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := client(t, func(ws *asrtest.Conn) {
				ws.CheckOpenAISetup("", nil, tc.want)
				ws.WriteText(asrtest.OpenAILiveSession)
				ws.TryRead()
			})
			st, err := c.Open(t.Context(), tc.request)
			if err != nil {
				t.Fatal(err)
			}
			st.Close()
		})
	}
}

func TestOpenAILiveErrors(t *testing.T) {
	for _, tc := range []struct {
		name, ack, event string
		kind             asr.Kind
	}{
		{"auth", `{"type":"error","error":{"code":"invalid_api_key","message":"wrong mock-openai-key private-term"}}`, "", asr.KindAuth},
		{"quota", asrtest.OpenAILiveSession, `{"type":"conversation.item.input_audio_transcription.failed","item_id":"a","error":{"code":"rate_limit_exceeded","message":"limit mock-openai-key private-term"}}`, asr.KindQuota},
		{"private error", asrtest.OpenAILiveSession, `{"type":"error","error":{"code":"private-term","type":"private-term","message":"private-term"}}`, asr.KindProtocol},
		{"wrong item", asrtest.OpenAILiveSession, `{"type":"conversation.item.input_audio_transcription.completed","item_id":"b","transcript":"wrong"}`, asr.KindProtocol},
		{"no final", asrtest.OpenAILiveSession, "", asr.KindProtocol},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := client(t, func(ws *asrtest.Conn) {
				ws.Read()
				ws.WriteText(tc.ack)
				if tc.kind == asr.KindAuth {
					return
				}
				if !ws.ReadOpenAIAudio(nil) {
					return
				}
				ws.WriteText(`{"type":"input_audio_buffer.committed","item_id":"a"}`)
				if tc.event != "" {
					ws.WriteText(tc.event)
				}
			})
			_, err := asr.StreamAll(t.Context(), c, asr.StreamRequest{}, asr.Silence(time.Second), asr.Feed{})
			if asr.KindOf(err) != tc.kind || strings.Contains(err.Error(), key) || strings.Contains(err.Error(), "private-term") {
				t.Fatalf("error: %v", err)
			}
		})
	}
}

func TestOpenAILiveCancel(t *testing.T) {
	for _, action := range []string{"Close", "cancel context"} {
		t.Run(action, func(t *testing.T) {
			done := make(chan struct{})
			c := client(t, func(ws *asrtest.Conn) {
				defer close(done)
				ws.Read()
				ws.WriteText(asrtest.OpenAILiveSession)
				ws.Read()
				ws.WriteText(`{"type":"conversation.item.input_audio_transcription.delta","item_id":"unfinished","delta":"preview"}`)
				if _, _, ok := ws.TryRead(); ok {
					t.Error("sent a message on cancel")
				}
			})
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			st, err := c.Open(ctx, asr.StreamRequest{})
			if err != nil {
				t.Fatal(err)
			}
			defer st.Close()
			if err := st.Send(asr.Silence(100 * time.Millisecond)); err != nil {
				t.Fatal(err)
			}
			if ev := <-st.Events(); ev.Kind != asr.EventPartial || ev.Text != "preview" {
				t.Fatalf("preview: %+v", ev)
			}
			if action == "Close" {
				st.Close()
			} else {
				cancel()
				if ev := <-st.Events(); ev.Kind != asr.EventError || asr.KindOf(ev.Err) != asr.KindCancelled {
					t.Fatalf("parent cancellation: %+v", ev)
				}
			}
			if ev, ok := <-st.Events(); ok {
				t.Fatalf("unexpected event: %+v", ev)
			}
			<-done
		})
	}
}

// A slow UI should see the current hypothesis on its next read. A ping
// after the burst ensures the reader has processed all preceding frames.
func TestSlowPreview(t *testing.T) {
	ready := make(chan error, 1)
	c := client(t, func(ws *asrtest.Conn) {
		ws.Read()
		ws.WriteText(asrtest.OpenAILiveSession)
		ws.Read()
		for range 40 {
			ws.WriteText(`{"type":"conversation.item.input_audio_transcription.delta","item_id":"a","delta":"x"}`)
		}
		go func() { ready <- ws.Ping(ws.Ctx) }()
		if !ws.ReadOpenAIAudio(nil) {
			return
		}
		ws.WriteText(`{"type":"input_audio_buffer.committed","item_id":"a"}`)
		ws.WriteText(`{"type":"conversation.item.input_audio_transcription.completed","item_id":"a","transcript":"corrected"}`)
	})
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	st, err := c.Open(ctx, asr.StreamRequest{})
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	if err := st.Send(asr.Silence(100 * time.Millisecond)); err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-ready:
		if err != nil {
			t.Fatal(err)
		}
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	if ev := <-st.Events(); ev.Kind != asr.EventPartial || ev.Text != strings.Repeat("x", 40) {
		t.Fatalf("stale preview: %+v", ev)
	}
	if err := st.Finish(); err != nil {
		t.Fatal(err)
	}
	if ev := <-st.Events(); ev.Kind != asr.EventFinal || ev.Text != "corrected" {
		t.Fatalf("final: %+v", ev)
	}
}

func TestOpenAILiveSessionMismatch(t *testing.T) {
	for _, tc := range []struct{ name, from, to string }{
		{"conversation", `"type":"transcription"`, `"type":"realtime"`},
		{"codec", "audio/pcm", "audio/pcmu"},
		{"rate", "24000", "16000"},
		{"VAD", "null", `{"type":"server_vad"}`},
		{"model", "gpt-live-transcribe", "gpt-transcribe"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := client(t, func(ws *asrtest.Conn) {
				ws.Read()
				ws.WriteText(strings.Replace(asrtest.OpenAILiveSession, tc.from, tc.to, 1))
			})
			st, err := c.Open(t.Context(), asr.StreamRequest{})
			if st != nil {
				st.Close()
			}
			if asr.KindOf(err) != asr.KindProtocol {
				t.Fatalf("accepted incompatible session: %v", err)
			}
		})
	}
}

func TestOpenAILivePrivateClose(t *testing.T) {
	c := client(t, func(ws *asrtest.Conn) {
		ws.Read()
		ws.WriteText(asrtest.OpenAILiveSession)
		if !ws.ReadOpenAIAudio(nil) {
			return
		}
		if err := ws.Close(websocket.StatusInternalError, "private-term"); err != nil {
			t.Error(err)
		}
	})
	_, err := asr.StreamAll(t.Context(), c, asr.StreamRequest{Prompt: "private-term"}, asr.Silence(time.Second), asr.Feed{})
	if asr.KindOf(err) != asr.KindServer || strings.Contains(err.Error(), "private-term") {
		t.Fatalf("close error: %v", err)
	}
}

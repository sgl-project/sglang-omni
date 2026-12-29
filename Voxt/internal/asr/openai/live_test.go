package openai

import (
	"context"
	"encoding/json"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/asrtest"
)

func liveClient(t *testing.T, handle func(*asrtest.Conn)) *Client {
	t.Helper()
	c, err := New(asr.Config{Model: "gpt-live-transcribe", Key: "test-key"})
	if err != nil {
		t.Fatal(err)
	}
	c.realtimeEndpoint = asrtest.WSServer(t, "/v1/realtime?intent=transcription", handle)
	c.realtimeFinishWait = 500 * time.Millisecond
	return c
}

const liveSession = `{"type":"session.updated","session":{"type":"transcription","audio":{"input":{"transcription":{"model":"gpt-live-transcribe"},"turn_detection":null}}}}`

func TestLiveTranscribe(t *testing.T) {
	const ack = `{"type":"input_audio_buffer.committed","item_id":"a"}`
	const final = `{"type":"conversation.item.input_audio_transcription.completed","item_id":"a","transcript":"你好，Voxt。"}`
	for _, tc := range []struct {
		name   string
		events []string
		fail   bool
	}{
		{"ack first", []string{ack, final}, false},
		{"completion first", []string{final, ack}, false},
		{"different item", []string{ack, strings.Replace(final, `"a"`, `"b"`, 1)}, true},
		{"preview only", []string{ack}, true},
		{"no acknowledgment", []string{final}, true},
		{"rejected", []string{`{"type":"error","error":{"message":"private prompt","code":"private code"}}`}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := liveClient(t, func(ws *asrtest.Conn) {
				_, data := ws.Read()
				var update struct {
					Session struct {
						Audio struct {
							Input struct {
								Transcription struct {
									Model, Prompt, Language string
									Languages, Keywords     []string
								}
								Turn json.RawMessage `json:"turn_detection"`
							}
						}
					}
				}
				if err := json.Unmarshal(data, &update); err != nil {
					t.Error(err)
					return
				}
				input := update.Session.Audio.Input
				tr := input.Transcription
				if tr.Model != "gpt-live-transcribe" || tr.Prompt != "a review" || tr.Language != "" || string(input.Turn) != "null" || !slices.Equal(tr.Languages, []string{"zh", "en", "yue"}) || !slices.Equal(tr.Keywords, []string{"Voxt"}) {
					t.Errorf("unexpected session: %s", data)
				}
				ws.WriteText(`{"type":"session.created"}`)
				ws.WriteText(liveSession)
				_, data = ws.Read()
				var appendEvent struct {
					Type  string
					Audio []byte
				}
				if json.Unmarshal(data, &appendEvent) != nil || appendEvent.Type != "input_audio_buffer.append" || len(appendEvent.Audio) != 4800 {
					t.Errorf("unexpected audio: %d bytes", len(appendEvent.Audio))
					return
				}
				ws.WriteText(`{"type":"conversation.item.input_audio_transcription.delta","item_id":"a","delta":"你好"}`)
				_, data = ws.Read()
				if string(data) != `{"type":"input_audio_buffer.commit"}` {
					t.Error("expected commit")
					return
				}
				for _, ev := range tc.events {
					ws.WriteText(ev)
				}
				ws.TryRead()
			})
			ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
			defer cancel()
			st, err := c.Open(ctx, asr.StreamRequest{Lang: "zh-Hans", LanguageHints: []string{"zh", "en-US", "English", "yue", "unknown"}, Prompt: "a review", Hints: []string{"Voxt", "<bad>", "two\nlines"}})
			if err != nil {
				t.Fatal(err)
			}
			defer st.Close()
			pcm := asr.Silence(100 * time.Millisecond)
			if err := st.Send(pcm[:1]); err != nil {
				t.Fatal(err)
			}
			if err := st.Send(pcm[1:]); err != nil {
				t.Fatal(err)
			}
			if ev := <-st.Events(); ev.Kind != asr.EventPartial || ev.Text != "你好" {
				t.Fatalf("preview: %+v", ev)
			}
			if err := st.Finish(); err != nil {
				t.Fatal(err)
			}
			ev := <-st.Events()
			if tc.fail {
				if got := st.(asr.Salvager).Salvage(); got == "你好，Voxt。" {
					t.Error("salvaged an unacknowledged completion ID")
				}
				if ev.Kind != asr.EventError || ev.Err == nil || strings.Contains(ev.Err.Error(), "private") {
					t.Fatalf("want safe error, got %+v", ev)
				}
			} else if ev.Kind != asr.EventFinal || ev.Text != "你好，Voxt。" || ev.Result.Model != c.model {
				t.Fatalf("final: %+v", ev)
			}
			if _, ok := <-st.Events(); ok {
				t.Fatal("extra event")
			}
		})
	}
}

func TestLiveTranscribeSetup(t *testing.T) {
	for _, tc := range []struct {
		name, reply string
		want        asr.Kind
	}{
		{"unexpected VAD", strings.Replace(liveSession, "null", `{"type":"server_vad"}`, 1), asr.KindProtocol},
		{"wrong model", strings.Replace(liveSession, LiveModel, "other", 1), asr.KindProtocol},
		{"bad key", `{"type":"error","error":{"code":"invalid_api_key","message":"private prompt"}}`, asr.KindAuth},
		{"rate limited", `{"type":"error","error":{"code":"rate_limit_exceeded","message":"private prompt"}}`, asr.KindQuota},
		{"closed", "", asr.KindNetwork},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := liveClient(t, func(ws *asrtest.Conn) {
				_, data := ws.Read()
				if strings.Contains(string(data), `"languages"`) || strings.Contains(string(data), `"keywords"`) {
					t.Error("unexpected implicit hints")
				}
				if tc.reply != "" {
					ws.WriteText(tc.reply)
				}
			})
			st, err := c.Open(t.Context(), asr.StreamRequest{})
			if err == nil {
				st.Close()
				t.Fatal("accepted invalid configuration")
			}
			if asr.KindOf(err) != tc.want || strings.Contains(err.Error(), "private") {
				t.Fatalf("unexpected setup error: %v", err)
			}
		})
	}
}

func TestLiveTranscribeCancel(t *testing.T) {
	c := liveClient(t, func(ws *asrtest.Conn) {
		ws.Read()
		ws.WriteText(liveSession)
		if _, _, ok := ws.TryRead(); ok {
			t.Error("cancel sent audio or committed a turn")
		}
	})
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	st, err := c.Open(ctx, asr.StreamRequest{})
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	cancel()
	ev := <-st.Events()
	if ev.Kind != asr.EventError || asr.KindOf(ev.Err) != asr.KindCancelled {
		t.Fatalf("canceled stream: %+v", ev)
	}
	if _, ok := <-st.Events(); ok {
		t.Fatal("extra event after cancel")
	}
}

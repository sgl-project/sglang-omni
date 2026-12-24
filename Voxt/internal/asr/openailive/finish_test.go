package openailive

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/asrtest"
)

// The phone waits for Events to close even if Finish returns an error.
// Neither a missing acknowledgment nor a missing final can leave it waiting.
func TestOpenAILiveFinish(t *testing.T) {
	for _, tc := range []struct {
		name  string
		audio []byte
		reply string
	}{
		{"empty", nil, ""},
		{"incomplete sample", []byte{1, 2, 3}, ""},
		{"only acknowledgment", asr.Silence(2 * time.Second), `{"type":"input_audio_buffer.committed","item_id":"a"}`},
		{"only completion", asr.Silence(2 * time.Second), `{"type":"conversation.item.input_audio_transcription.completed","item_id":"a","transcript":"unconfirmed"}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			done := make(chan struct{})
			endpoint := asrtest.WSServer(t, "/v1/realtime", func(ws *asrtest.Conn) {
				defer close(done)
				ws.Read()
				ws.WriteText(asrtest.OpenAILiveSession)
				if tc.reply != "" {
					var total int
					if !ws.ReadOpenAIAudio(func(frame []byte) {
						if len(frame) > 48000 {
							t.Errorf("oversize append: %d", len(frame))
						}
						total += len(frame)
					}) {
						return
					}
					if total != 96000 {
						t.Errorf("two seconds of PCM: %d bytes", total)
					}
					ws.WriteText(tc.reply)
				}
				if _, _, ok := ws.TryRead(); ok {
					t.Error("unexpected message after finish")
				}
			})
			c, err := New(asr.Config{Endpoint: endpoint, Key: "test-key"})
			if err != nil {
				t.Fatal(err)
			}
			c.finalTimeout = 250 * time.Millisecond
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			st, err := c.Open(ctx, asr.StreamRequest{})
			if err != nil {
				t.Fatal(err)
			}
			defer st.Close()
			if err := st.Send(tc.audio); err != nil {
				t.Fatal(err)
			}
			err = st.Finish()
			want := asr.KindNetwork
			if tc.reply == "" {
				want = asr.KindAudio
				if asr.KindOf(err) != want {
					t.Fatalf("invalid audio: %v", err)
				}
			} else if err != nil {
				t.Fatalf("Finish: %v", err)
			}
			ev := <-st.Events()
			var failure *asr.Error
			if ctx.Err() != nil || ev.Kind != asr.EventError || !errors.As(ev.Err, &failure) || failure.Kind != want || failure.Retryable != (tc.reply != "") {
				t.Fatalf("terminal event: %+v, context: %v", ev, ctx.Err())
			}
			if _, ok := <-st.Events(); ok {
				t.Error("extra terminal event")
			}
			<-done
		})
	}
}

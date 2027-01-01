package muse

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/asrtest"
)

func TestFinishNeedsNormalClose(t *testing.T) {
	for _, final := range []bool{false, true} {
		name := "partial"
		if final {
			name = "final"
		}
		t.Run(name, func(t *testing.T) {
			endpoint := asrtest.WSServer(t, "/realtime", func(c *asrtest.Conn) {
				c.Read()
				c.WriteText(`{"sessionId":"test"}`)
				if _, end := c.Read(); string(end) != `{"type":"endStream"}` {
					t.Errorf("endStream: %s", end)
					return
				}
				if final {
					c.WriteText(`{"type":"transcript","transcript":"done","final":true}`)
				} else {
					c.WriteText(`{"type":"transcript","transcript":"prefix","final":false}`)
				}
				c.TryRead()
			})
			client, err := New(asr.Config{Key: "test-only", Endpoint: endpoint})
			if err != nil {
				t.Fatal(err)
			}
			client.finalTimeout = 200 * time.Millisecond
			st, err := client.Open(t.Context(), asr.StreamRequest{})
			if err != nil {
				t.Fatal(err)
			}
			defer st.Close()
			if err := st.Finish(); err != nil {
				t.Fatal(err)
			}
			watchdog := time.After(3 * time.Second)
			var terminal int
			for {
				select {
				case ev, ok := <-st.Events():
					if !ok {
						if terminal != 1 {
							t.Fatalf("got %d timeout errors", terminal)
						}
						return
					}
					if ev.Kind == asr.EventPartial {
						continue
					}
					e, ok := ev.Err.(*asr.Error)
					if ev.Kind != asr.EventError || !ok || e.Kind != asr.KindNetwork || !e.Retryable || e.Provider != ID {
						t.Fatalf("unexpected event: %+v", ev)
					}
					terminal++
				case <-watchdog:
					t.Fatal("events still open after Finish")
				}
			}
		})
	}
}

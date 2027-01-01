package main

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/coder/websocket"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

// A gateway that refuses the client runs, so the card says what to do instead.
func TestSGLiveGatewayRefusesTheClient(t *testing.T) {
	for name, tc := range map[string]struct {
		first string // what the gateway says; "": it closes the connection as taken
		want  string
	}{
		"too old": {`{"type":"session_state","connected":true}`, "This SGLive gateway is too old for Voxt. Update it."},
		"in use":  {"", "Another client uses SGLive on this desktop. Close it, then try again."},
	} {
		t.Run(name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				conn, err := websocket.Accept(w, r, nil)
				if err != nil {
					t.Error(err)
					return
				}
				defer conn.CloseNow()
				if tc.first == "" {
					_ = conn.Close(4001, "") // the client may have left
					return
				}
				if err := conn.Write(r.Context(), websocket.MessageText, []byte(tc.first)); err != nil {
					t.Error(err)
				}
				_, _, _ = conn.Read(r.Context()) // the client leaves
			}))
			defer server.Close()
			a, item := speakToSGLive(t, "ws"+strings.TrimPrefix(server.URL, "http"), "send the form")
			a.pump("the failure", func() bool { return item.snap.State == harness.Failed })
			if problem := sgliveCard(a, item).Problem; problem == nil || problem.Text != tc.want {
				t.Fatalf("problem %+v", problem)
			}
		})
	}
}

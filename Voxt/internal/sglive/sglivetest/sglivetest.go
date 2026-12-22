// Package sglivetest plays a recorded session of the real gateway to a client.
package sglivetest

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/coder/websocket"
)

// Lines reads a recording: "> " is a message of the client, "< " one of the
// gateway.
func Lines(t *testing.T, path string) []string {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return strings.Split(strings.TrimSpace(string(data)), "\n")
}

// Serve plays lines to one client and returns the address to dial. It checks
// each message of the client against the recording, and sends a frame first, as
// the gateway does all the time.
func Serve(t *testing.T, lines []string) string {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			t.Error(err)
			return
		}
		defer conn.CloseNow()
		ctx := context.WithoutCancel(r.Context())
		send := func(text string) {
			if err := conn.Write(ctx, websocket.MessageText, []byte(text)); err != nil {
				t.Errorf("send %.80s: %v", text, err)
			}
		}
		send(`{"type":"frame","jpeg":"` + strings.Repeat("A", 1<<20) + `"}`)
		for _, line := range lines {
			if text, ok := strings.CutPrefix(line, "< "); ok {
				send(text)
				continue
			}
			_, got, err := conn.Read(ctx)
			if err != nil {
				t.Errorf("waiting for %s: %v", line, err)
				return
			}
			var a, b any
			if json.Unmarshal(got, &a) != nil || json.Unmarshal([]byte(line[2:]), &b) != nil || !reflect.DeepEqual(a, b) {
				t.Errorf("client sent %s, recorded %s", got, line[2:])
			}
		}
		_, _, _ = conn.Read(ctx) // until the client leaves
	}))
	t.Cleanup(server.Close)
	return "ws" + strings.TrimPrefix(server.URL, "http") + "/ws"
}

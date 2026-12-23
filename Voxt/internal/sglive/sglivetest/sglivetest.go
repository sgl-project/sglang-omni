// Package sglivetest plays a recorded session of the real gateway to a client.
package sglivetest

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"reflect"
	"slices"
	"strings"
	"sync"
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

// Broken is a line at which the gateway breaks the connection. The next client
// gets the lines after it.
const Broken = "broken"

// Serve plays lines to one client and returns the address to dial. It checks
// each message against the recording. A frame can arrive before the gateway
// receives the client's preference, and older gateways keep sending frames.
func Serve(t *testing.T, lines []string) string {
	t.Helper()
	var mu sync.Mutex // guards lines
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
		mu.Lock()
		part := lines
		if i := slices.Index(lines, Broken); i >= 0 {
			part, lines = lines[:i], lines[i+1:]
		} else {
			lines = nil
		}
		last := lines == nil
		mu.Unlock()
		for _, line := range part {
			if text, ok := strings.CutPrefix(line, "< "); ok {
				send(text)
				continue
			}
			_, got, err := conn.Read(ctx)
			if err != nil {
				t.Errorf("waiting for %s: %v", line, err)
				return
			}
			var a, b map[string]any
			if json.Unmarshal(got, &a) != nil || json.Unmarshal([]byte(line[2:]), &b) != nil {
				t.Errorf("client sent %s, recorded %s", got, line[2:])
				continue
			}
			if _, ok := b["pid"]; ok {
				b["pid"] = float64(os.Getpid()) // the recording has another process's
			}
			if _, recorded := b["frames"]; !recorded && b["type"] == "hello" {
				// The recordings predate the preview preference. Check it on every dial.
				b["frames"] = false
			}
			if !reflect.DeepEqual(a, b) {
				t.Errorf("client sent %s, want %v", got, b)
			}
		}
		if last {
			_, _, _ = conn.Read(ctx) // until the client leaves
		}
	}))
	t.Cleanup(server.Close)
	return "ws" + strings.TrimPrefix(server.URL, "http") + "/ws"
}

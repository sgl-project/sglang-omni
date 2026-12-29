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

// EitherOrder is a line before two messages of the client that can come in either
// order.
const EitherOrder = "either order"

// ready is in the first line that a gateway sends.
const ready = `"type": "ready"`

// Serve plays lines to one client and returns the address to dial. It checks
// each message of the client against the recording. It says ready first, that of a
// browser if the lines do not, and then sends a frame, as an older gateway does.
// The client's own request ids replace the recorded ones. A composing message that
// the lines do not have is skipped: when it comes depends on the user.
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
		mu.Lock()
		part := lines
		if i := slices.Index(lines, Broken); i >= 0 {
			part, lines = lines[:i], lines[i+1:]
		} else {
			lines = nil
		}
		last := lines == nil
		mu.Unlock()
		if len(part) > 0 && strings.Contains(part[0], ready) {
			send(part[0][2:])
			part = part[1:]
		} else {
			send(`{"type":"ready","screen":"browser"}`)
		}
		send(`{"type":"frame","jpeg":"` + strings.Repeat("A", 1<<20) + `"}`)
		ids := strings.NewReplacer()
		var pairs []string        // a recorded id, and the client's for it
		part = slices.Clone(part) // two lines can change places
		either := false
		conversations := map[string]string{} // the client's for each recorded one
		for i := range part {
			line := part[i]
			if line == EitherOrder {
				either = true
				continue
			}
			if text, ok := strings.CutPrefix(line, "< "); ok {
				send(ids.Replace(text))
				continue
			}
			var a, b map[string]any
			if err := json.Unmarshal([]byte(line[2:]), &b); err != nil {
				t.Errorf("recorded %s: %v", line, err)
				return
			}
			var got []byte
			for a == nil || a["type"] == "composing" && b["type"] != "composing" {
				if _, got, err = conn.Read(ctx); err != nil {
					t.Errorf("waiting for %s: %v", line, err)
					return
				}
				a = nil
				if err := json.Unmarshal(got, &a); err != nil {
					t.Errorf("client sent %s: %v", got, err)
					return
				}
			}
			if either && a["type"] != b["type"] {
				part[i+1], line = line, part[i+1]
				b = nil
				if err := json.Unmarshal([]byte(line[2:]), &b); err != nil {
					t.Errorf("recorded %s: %v", line, err)
					return
				}
			}
			either = false
			key := map[any]string{"text": "id", "question_response": "request"}[b["type"]]
			if key != "" && a["type"] == b["type"] {
				sent, _ := a[key].(string)
				recorded, _ := b[key].(string)
				if sent == "" || slices.Contains(pairs, `"request": "`+sent+`"`) {
					t.Errorf("client sent %s, want an id of its own", got)
				}
				pairs = append(pairs, `"request": "`+recorded+`"`, `"request": "`+sent+`"`)
				ids, b[key] = strings.NewReplacer(pairs...), sent
			}
			sent, _ := a["conversation"].(string)
			if recorded, ok := b["conversation"].(string); ok && a["type"] == b["type"] {
				for name, other := range conversations {
					if (name == recorded) != (other == sent) {
						t.Errorf("client sent %s, which is not of the conversation %s", got, recorded)
					}
				}
				conversations[recorded], b["conversation"] = sent, sent
			} else if sent != "" { // the other recordings predate it
				delete(a, "conversation")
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
		for err = nil; last && err == nil; { // until the client leaves
			_, _, err = conn.Read(ctx)
		}
	}))
	t.Cleanup(server.Close)
	return "ws" + strings.TrimPrefix(server.URL, "http") + "/ws"
}

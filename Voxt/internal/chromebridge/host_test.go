//go:build darwin || linux

package chromebridge

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"io"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func bridgeDir(t *testing.T) string {
	t.Helper()
	// Use a short path for macOS's 104-byte socket address.
	dir, err := os.MkdirTemp("/tmp", "voxt-native-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := os.RemoveAll(dir); err != nil {
			t.Error(err)
		}
	})
	path, err := filepath.EvalSymlinks(dir)
	if err != nil {
		t.Fatal(err)
	}
	return path
}

func TestSocketOwnership(t *testing.T) {
	dir := bridgeDir(t)
	path := filepath.Join(dir, "bridge.sock")
	if err := os.WriteFile(path, []byte("keep"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, _, err := listen(dir); err == nil {
		t.Fatal("overwrote non-socket")
	}
	if b, err := os.ReadFile(path); err != nil || string(b) != "keep" {
		t.Fatal("changed file")
	}
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(dir, filepath.Join(dir, "alias")); err != nil {
		t.Fatal(err)
	}
	if _, _, err := listen(filepath.Join(dir, "alias")); err == nil {
		t.Fatal("followed alias")
	}
	if err := os.Chmod(dir, 0755); err != nil {
		t.Fatal(err)
	}
	if _, _, err := listen(dir); err == nil {
		t.Fatal("shared directory accepted")
	}
	if err := os.Chmod(dir, 0700); err != nil {
		t.Fatal(err)
	}
	ln, lock, err := listen(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer lock.Close()
	defer ln.Close()
	if _, _, err := listen(dir); err == nil {
		t.Fatal("allowed two hosts")
	}
	if i, err := os.Stat(path); err != nil || i.Mode().Perm() != 0600 {
		t.Fatal("socket not private")
	}
}

func TestNativeOrigin(t *testing.T) {
	id := strings.Repeat("a", 32)
	origin := "chrome-extension://" + id + "/"
	t.Setenv("HOME", bridgeDir(t))
	for _, args := range [][]string{nil, {origin, origin}, {origin + "?"}, {"chrome-extension://" + strings.Repeat("b", 32) + "/"}} {
		if err := Run(id, args, strings.NewReader(""), io.Discard); err == nil {
			t.Fatal("bad caller accepted")
		}
	}
	if err := Run(id, []string{origin}, strings.NewReader(""), io.Discard); err != nil {
		t.Fatal(err)
	}
}

func TestRelay(t *testing.T) {
	for _, mode := range []string{"ordinary", "cancel", "wrong-origin", "wrong-session", "pipelined"} {
		t.Run(mode, func(t *testing.T) {
			dir := bridgeDir(t)
			ln, lock, err := listen(dir)
			if err != nil {
				t.Fatal(err)
			}
			defer lock.Close()
			defer ln.Close()
			browser, host := net.Pipe()
			defer host.Close()
			defer browser.Close()
			by := time.Now().Add(5 * time.Second)
			if err := browser.SetDeadline(by); err != nil {
				t.Fatal(err)
			}
			done := make(chan error, 1)
			go func() { done <- serve(ln, host, host) }()
			c, err := net.Dial("unix", ln.Addr().String())
			if err != nil {
				t.Fatal(err)
			}
			defer c.Close()
			if err := c.SetDeadline(by); err != nil {
				t.Fatal(err)
			}
			use := json.NewEncoder(c)
			got := json.NewDecoder(c)
			next := func() request {
				t.Helper()
				var n uint32
				if err := binary.Read(browser, binary.NativeEndian, &n); err != nil || n > maxRequest {
					t.Fatalf("frame: %v %d", err, n)
				}
				data := make([]byte, n)
				if _, err := io.ReadFull(browser, data); err != nil {
					t.Fatal(err)
				}
				r, _, err := parse(data)
				if err != nil {
					t.Fatal(err)
				}
				return r
			}
			respond := func(r request, text string) {
				t.Helper()
				data, err := json.Marshal(reply{r.ID, r.Session, true, &text, nil})
				if err != nil {
					t.Fatal(err)
				}
				if err := binary.Write(browser, binary.NativeEndian, uint32(len(data))); err != nil {
					t.Fatal(err)
				}
				if _, err := browser.Write(data); err != nil {
					t.Fatal(err)
				}
			}
			r := request{requestID(), requestID(), "open", "https://example.org/"}
			if err := use.Encode(r); err != nil {
				t.Fatal(err)
			}
			if rec := next(); rec != r {
				t.Fatal("request altered")
			}
			stale := r
			stale.Session = requestID()
			respond(stale, "wrong session")
			respond(r, "opened")
			var answer reply
			if err := got.Decode(&answer); err != nil || answer.Result == nil || *answer.Result != "opened" {
				t.Fatalf("open reply: %v", err)
			}
			r.Action = "read"
			r.ID = requestID()
			original := r.Session
			if mode == "wrong-origin" {
				r.URL = "https://other.test/"
			}
			if mode == "wrong-session" {
				r.Session = requestID()
			}
			if err := use.Encode(r); err != nil {
				t.Fatal(err)
			}
			if mode != "wrong-origin" && mode != "wrong-session" {
				if next() != r {
					t.Fatal("lost read")
				}
				switch mode {
				case "ordinary":
					respond(r, "hello\n世界")
					if err := got.Decode(&answer); err != nil || !answer.OK || *answer.Result != "hello\n世界" {
						t.Fatal("bad read")
					}
					r.Action = "close"
					r.ID = requestID()
					r.URL = ""
					if err := use.Encode(r); err != nil {
						t.Fatal(err)
					}
				case "cancel":
					c.Close()
				case "pipelined":
					if err := use.Encode(r); err != nil {
						t.Fatal(err)
					}
				}
			}
			closeRequest := next()
			if closeRequest.Action != "close" || closeRequest.Session != original {
				t.Fatal("did not close original task")
			}
			if mode == "ordinary" {
				respond(closeRequest, "closed")
				if err := got.Decode(&answer); err != nil || *answer.Result != "closed" {
					t.Fatal("close reply")
				}
			}
			browser.Close()
			select {
			case err := <-done:
				if err != nil {
					t.Fatal(err)
				}
			case <-time.After(5 * time.Second):
				t.Fatal("host did not exit")
			}
		})
	}
}

func TestMalformedWire(t *testing.T) {
	r := request{requestID(), requestID(), "open", "https://example.org/"}
	data, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	good := string(data)
	for _, s := range []string{
		good + good, strings.Replace(good, "open", "click", 1), strings.Replace(good, "https:", "file:", 1),
		strings.Replace(good, "example.org", "abc@example.org", 1), strings.Replace(good, "example.org", "example.org:8000", 1),
		strings.Replace(good, "example.org", strings.Repeat("x", 4097), 1), strings.Replace(good, "session", "SESSION", 1),
		`{"id":"x",` + good[1:], strings.Replace(good, r.ID, "invalid", 1), strings.Replace(good, r.Session, "", 1),
	} {
		if _, _, err := parse([]byte(s)); err == nil {
			t.Fatalf("accepted invalid request %.32s", s)
		}
	}
	for _, size := range []uint32{0, 2, maxReply + 1} {
		var buf bytes.Buffer
		if err := binary.Write(&buf, binary.NativeEndian, size); err != nil {
			t.Fatal(err)
		}
		buf.WriteString("{}")
		if _, err := readReply(&buf); err == nil {
			t.Fatal("bad native length/schema accepted")
		}
	}
}

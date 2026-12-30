//go:build darwin || linux

package chromebridge

import (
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

// rig is a host with a Chrome that the test plays.
type rig struct {
	t      *testing.T
	chrome net.Conn
	got    chan request
	done   chan error
}

func start(t *testing.T) *rig {
	t.Helper()
	t.Setenv("HOME", bridgeDir(t))
	dir, err := Dir()
	if err != nil {
		t.Fatal(err)
	}
	ln, lock, err := listen(dir)
	if err != nil {
		t.Fatal(err)
	}
	token, err := newToken(dir)
	if err != nil {
		t.Fatal(err)
	}
	chrome, host := net.Pipe()
	r := &rig{t: t, chrome: chrome, got: make(chan request, 100), done: make(chan error, 1)}
	go func() {
		r.done <- serve(ln, token, host, host)
		lock.Close()
		host.Close()
	}()
	t.Cleanup(func() { chrome.Close() })
	r.say(reply{Version: version, Account: "install-one"})
	go func() {
		for {
			frame, err := readFrame(chrome)
			var got request
			if err != nil || parse(frame, &got) != nil {
				close(r.got)
				return
			}
			r.got <- got
		}
	}()
	if account, err := Account(); err != nil || account != "install-one" {
		t.Fatal(account, err)
	}
	return r
}

func (r *rig) say(message reply) {
	r.t.Helper()
	data, err := json.Marshal(message)
	if err != nil {
		r.t.Fatal(err)
	}
	if _, err := r.chrome.Write(append(binary.NativeEndian.AppendUint32(nil, uint32(len(data))), data...)); err != nil {
		r.t.Fatal(err)
	}
}

// next is what the extension gets, nothing if that is too long in coming.
func (r *rig) next() request {
	select {
	case got := <-r.got:
		return got
	case <-time.After(5 * time.Second):
		r.t.Fatal("nothing reached the extension")
		return request{}
	}
}

func (r *rig) silent() {
	r.t.Helper()
	select {
	case got := <-r.got:
		r.t.Fatalf("reached the extension: %+v", got)
	case <-time.After(50 * time.Millisecond):
	}
}

// page is a work connection, as the plugin has it.
type page struct {
	t *testing.T
	net.Conn
	replies *json.Decoder
}

func dial(t *testing.T) *page {
	t.Helper()
	dir, err := Dir()
	if err != nil {
		t.Fatal(err)
	}
	c, err := net.Dial("unix", filepath.Join(dir, socketFile))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	if err := c.SetDeadline(time.Now().Add(10 * time.Second)); err != nil {
		t.Fatal(err)
	}
	return &page{t, c, json.NewDecoder(c)}
}

func open(t *testing.T, session, origin string) *page {
	t.Helper()
	p := dial(t)
	p.send(`{"session":"` + session + `","origin":"` + origin + `"}`)
	if got := p.reply(); !got.OK || got.Account != "install-one" {
		t.Fatalf("%+v", got)
	}
	return p
}

func (p *page) send(line string) {
	p.t.Helper()
	if _, err := io.WriteString(p, line+"\n"); err != nil {
		p.t.Fatal(err)
	}
}

func (p *page) reply() (r reply) {
	p.t.Helper()
	if err := p.replies.Decode(&r); err != nil {
		p.t.Fatal(err)
	}
	return r
}

const (
	siteA = "https://a.example"
	siteB = "https://b.example:8443"
	openA = `{"action":"open","url":"https://a.example/inbox?x=1#top"}`
	readA = `{"action":"call","name":"read","args":{"url":"https://a.example/"}}`
	where = `{"action":"where"}`
)

func TestNativeOrigin(t *testing.T) {
	id := strings.Repeat("a", 32)
	origin := "chrome-extension://" + id + "/"
	t.Setenv("HOME", bridgeDir(t))
	for _, args := range [][]string{nil, {origin, origin}, {origin + "?"}, {"chrome-extension://" + strings.Repeat("b", 32) + "/"}} {
		if err := Run(id, args, strings.NewReader(""), io.Discard); err == nil || !strings.Contains(err.Error(), "origin") {
			t.Fatal("bad caller accepted", err)
		}
	}
	old := `{"ok":false,"version":1,"account":"install-one"}`
	if err := Run(id, []string{origin}, strings.NewReader("\x30\x00\x00\x00"+old), io.Discard); err == nil {
		t.Fatal("another version accepted")
	}
}

func TestGrantRequiredPerOrigin(t *testing.T) {
	r := start(t)
	a, b := open(t, "session-one", siteA), open(t, "session-one", siteB)
	for _, line := range []string{openA, readA, where} {
		a.send(line)
		if a.reply().OK {
			t.Fatal("went on without a grant:", line)
		}
	}
	for _, wrong := range [][3]string{
		{"session-two", siteA, "install-one"}, {"session-one", "https://c.example", "install-one"}, {"session-one", siteA, "install-two"},
	} {
		if Grant(wrong[0], wrong[1], wrong[2]) == nil {
			t.Fatal("granted", wrong)
		}
	}
	if err := Grant("session-one", siteA, "install-one"); err != nil {
		t.Fatal(err)
	}
	b.send(`{"action":"open","url":"https://b.example:8443/"}`)
	if b.reply().OK {
		t.Fatal("a grant covers another site")
	}
	a.send(`{"action":"open","url":"https://b.example:8443/"}`)
	if a.reply().OK {
		t.Fatal("a connection reaches another site")
	}
	r.silent()
	a.send(openA)
	got := r.next()
	if got.Action != "open" || got.Session != "session-one" || got.Origin != siteA || got.URL != "https://a.example/inbox?x=1#top" {
		t.Fatalf("%+v", got)
	}
	r.say(reply{ID: "another", OK: true}) // is nobody's
	r.say(reply{ID: got.ID, OK: true, Result: json.RawMessage(`{"text":"世界"}`)})
	if answer := a.reply(); !answer.OK || string(answer.Result) != `{"text":"世界"}` {
		t.Fatalf("%+v", answer)
	}
	a.Close()
	if got := r.next(); got.Action != "close" || got.Origin != siteA {
		t.Fatalf("the page outlives its task: %+v", got)
	}
	r.chrome.Close()
	if err := <-r.done; err != nil {
		t.Fatal(err)
	}
	if _, err := Account(); err == nil {
		t.Fatal("a host without Chrome answers")
	}
}

func TestGrantEndsWithTheStep(t *testing.T) {
	r := start(t)
	a := open(t, "session-one", siteA)
	if err := Grant("session-one", siteA, "install-one"); err != nil {
		t.Fatal(err)
	}
	if err := End("session-one"); err != nil {
		t.Fatal(err)
	}
	for _, line := range []string{openA, readA, strings.Replace(readA, "read", "act", 1)} {
		a.send(line)
		if a.reply().OK {
			t.Fatal("the grant outlived its step:", line)
		}
	}
	r.silent()
	// What the next card has to tell can still be found out.
	for _, line := range []string{where, strings.Replace(readA, "read", "facts", 1)} {
		a.send(line)
		r.say(reply{ID: r.next().ID, OK: true})
		if !a.reply().OK {
			t.Fatal("refused:", line)
		}
	}
}

func TestWorkConnectionCannotGrant(t *testing.T) {
	r := start(t)
	a := open(t, "session-one", siteA)
	for _, line := range []string{
		`{"token":"wrong","method":"grant","session":"session-one","origin":"` + siteA + `","account":"install-one"}`,
		`{"token":"","method":"grant","session":"session-one","origin":"` + siteA + `","account":"install-one"}`,
	} {
		c := dial(t)
		c.send(line)
		var got reply
		if c.replies.Decode(&got); got.OK {
			t.Fatal("granted:", line)
		}
	}
	a.send(readA)
	if a.reply().OK {
		t.Fatal("read")
	}
	a.send(`{"token":"wrong","method":"grant","session":"session-one","origin":"` + siteA + `"}`)
	if err := a.replies.Decode(&reply{}); err == nil {
		t.Fatal("a work connection takes orders")
	}
	r.next() // its page is closed
	r.silent()
}

func TestRevokeStopsRunningPage(t *testing.T) {
	r := start(t)
	a, other := open(t, "session-one", siteA), open(t, "session-two", siteA)
	for _, session := range []string{"session-one", "session-two"} {
		if err := Grant(session, siteA, "install-one"); err != nil {
			t.Fatal(err)
		}
	}
	a.send(readA)
	running := r.next()
	if err := Revoke("session-one"); err != nil {
		t.Fatal(err)
	}
	if got := r.next(); got.Action != "close" || got.Session != "session-one" {
		t.Fatalf("%+v", got)
	}
	r.say(reply{ID: running.ID, OK: true, Result: json.RawMessage(`"late"`)})
	if got := (reply{}); a.replies.Decode(&got) == nil && got.OK {
		t.Fatal("a revoked page was read")
	}
	if Grant("session-one", siteA, "install-one") == nil {
		t.Fatal("the connection is still there")
	}
	other.send(where)
	r.say(reply{ID: r.next().ID, OK: true})
	if !other.reply().OK {
		t.Fatal("another task was stopped too")
	}
}

func TestMalformedWire(t *testing.T) {
	for line, valid := range map[string]bool{
		openA: true, readA: true, where: true,
		`{"action":"open","url":"https://x@a.example/"}`:                false,
		`{"action":"open","url":"http://a.example/"}`:                   false,
		`{"action":"open","url":"https://a.example:444/"}`:              false,
		`{"action":"open","url":"https://a.example\\@b.example:8443/"}`: false,
		`{"action":"call","name":"constructor"}`:                        false,
		`{"action":"show"}`:                                             true,
		`{"action":"show","url":"https://a.example/"}`:                  false,
		`{"action":"close"}`:                                            false,
		`{"action":"where","origin":"https://b.example:8443"}`:          false,
		`{"action":"where","more":1}`:                                   false,
		where + where:                                                   false,
	} {
		var r request
		err := parse([]byte(line), &r)
		if err == nil {
			_, err = r.check(siteA)
		}
		if (err == nil) != valid {
			t.Errorf("%s: %v", line, err)
		}
	}
	for _, origin := range []string{"", "https://", "http://a.example", "https://A.example", "https://a.example/", "https://u@a.example"} {
		if validOrigin(origin) {
			t.Errorf("%q is no origin", origin)
		}
	}
	for _, frame := range []string{"\x00\x00\x00\x00", "\xff\xff\xff\xff{}", "\x05\x00\x00\x00{}"} {
		if _, err := readFrame(strings.NewReader(frame)); err == nil {
			t.Errorf("%q accepted", frame)
		}
	}
}

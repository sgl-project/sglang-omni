//go:build darwin || linux

package chromebridge

import (
	"bufio"
	"context"
	"crypto/rand"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"io"
	"net"
	"os"
	"path/filepath"
	"sync"
	"syscall"
	"time"
)

// Listen in a per-user directory and keep its advisory lock until shutdown.
// A second browser profile must never replace the first one's live socket.
func listen(dir string) (*net.UnixListener, *os.File, error) {
	if !filepath.IsAbs(dir) || filepath.Clean(dir) != dir {
		return nil, nil, errInvalid
	}
	if err := os.MkdirAll(dir, 0700); err != nil {
		return nil, nil, err
	}
	actual, err := filepath.EvalSymlinks(dir)
	if err != nil || actual != dir {
		return nil, nil, errors.New("unsafe bridge directory")
	}
	lock, err := os.Open(dir)
	if err != nil {
		return nil, nil, err
	}
	ready := false
	defer func() {
		if !ready {
			lock.Close()
		}
	}()
	info, err := lock.Stat()
	if err != nil || !info.IsDir() || info.Mode().Perm() != 0700 || !owned(info) {
		return nil, nil, errors.New("private bridge directory required")
	}
	if err := syscall.Flock(int(lock.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		return nil, nil, err
	}
	path := filepath.Join(dir, socketFile)
	if old, err := os.Lstat(path); err == nil {
		if old.Mode()&os.ModeSocket == 0 || !owned(old) {
			return nil, nil, errors.New("unsafe bridge socket")
		}
		if err := os.Remove(path); err != nil {
			return nil, nil, err
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return nil, nil, err
	}
	ln, err := net.ListenUnix("unix", &net.UnixAddr{Name: path, Net: "unix"})
	if err != nil {
		return nil, nil, err
	}
	if err := os.Chmod(path, 0600); err != nil {
		ln.Close()
		return nil, nil, err
	}
	ready = true
	return ln, lock, nil
}

func owned(info os.FileInfo) bool {
	st, ok := info.Sys().(*syscall.Stat_t)
	return ok && int(st.Uid) == os.Geteuid()
}

// Run is the native host entry point. The calling Chrome profile owns the
// process lifetime. No task, URL or browser data is written to the console.
func Run(id string, args []string, in io.Reader, out io.Writer) error {
	if !extension.MatchString(id) || len(args) != 1 || args[0] != "chrome-extension://"+id+"/" {
		return errors.New("unexpected extension origin")
	}
	dir, err := Dir()
	if err != nil {
		return err
	}
	ln, lock, err := listen(dir)
	if err != nil {
		return err
	}
	defer lock.Close()
	defer ln.Close()
	token, err := newToken(dir)
	if err != nil {
		return err
	}
	defer os.Remove(filepath.Join(dir, controlFile))
	return serve(ln, token, in, out)
}

// newToken writes a new word for control connections. A file that is there
// is replaced, never written into.
func newToken(dir string) (string, error) {
	token, path := rand.Text(), filepath.Join(dir, controlFile)
	if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
		return "", err
	}
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return "", err
	}
	_, err = f.WriteString(token)
	return token, errors.Join(err, f.Close())
}

// host passes on what the grants allow.
type host struct {
	token, account string

	mu    sync.Mutex
	out   io.Writer
	calls map[string]chan reply // by the ID the extension answers
	works map[*work]bool
}

// work is the connection for the pages of one origin in one session.
type work struct {
	session, origin string
	conn            net.Conn
	ctx             context.Context
	cancel          context.CancelFunc

	known bool      // it had a grant
	until time.Time // the end of the last one
}

const (
	grantFor = time.Minute
	callWait = time.Minute
)

func serve(ln net.Listener, token string, in io.Reader, out io.Writer) error {
	first, err := readFrame(in)
	var hello reply
	if err != nil || parse(first, &hello) != nil || hello.Version != version || !name.MatchString(hello.Account) {
		return errors.New("the extension and its host do not fit together")
	}
	h := &host{token: token, account: hello.Account, out: out, calls: map[string]chan reply{}, works: map[*work]bool{}}
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			go h.accept(c)
		}
	}()
	defer ln.Close()
	for {
		frame, err := readFrame(in)
		if err != nil {
			h.revoke("")
			if errors.Is(err, io.EOF) || errors.Is(err, io.ErrClosedPipe) {
				return nil
			}
			return err
		}
		var r reply
		if parse(frame, &r) != nil {
			return errInvalid
		}
		h.mu.Lock()
		if call := h.calls[r.ID]; call != nil {
			call <- r // it has room for its one reply
			delete(h.calls, r.ID)
		}
		h.mu.Unlock()
	}
}

func (h *host) accept(c net.Conn) {
	defer c.Close()
	lines := bufio.NewScanner(c)
	lines.Buffer(nil, maxRequest)
	if c.SetDeadline(time.Now().Add(5*time.Second)) != nil || !lines.Scan() {
		return
	}
	var o order
	if parse(lines.Bytes(), &o) == nil && o.Token != "" {
		answer(c, h.obey(o))
		return
	}
	var r request
	if parse(lines.Bytes(), &r) != nil || !name.MatchString(r.Session) || !validOrigin(r.Origin) || r.Action != "" || c.SetDeadline(time.Time{}) != nil {
		return
	}
	w := &work{session: r.Session, origin: r.Origin, conn: c}
	w.ctx, w.cancel = context.WithCancel(context.Background())
	h.mu.Lock()
	for old := range h.works {
		if old.session == w.session && old.origin == w.origin {
			h.dropLocked(old)
		}
	}
	h.works[w] = true
	h.mu.Unlock()
	defer h.drop(w)
	answer(c, reply{OK: true, Account: h.account})
	requests := make(chan request)
	go func() {
		// The end of the connection also ends what runs for it.
		defer h.drop(w)
		for lines.Scan() {
			var r request
			if parse(lines.Bytes(), &r) != nil {
				return
			}
			select {
			case requests <- r:
			case <-w.ctx.Done():
				return
			}
		}
	}()
	for {
		select {
		case <-w.ctx.Done():
			return
		case r := <-requests:
			answer(c, h.pass(w, r))
		}
	}
}

func answer(c net.Conn, r reply) {
	e := json.NewEncoder(c)
	e.SetEscapeHTML(false)
	if c.SetWriteDeadline(time.Now().Add(5*time.Second)) != nil || e.Encode(r) != nil {
		c.Close() // whoever reads it learns of that
	}
}

func refused(why string) reply { return reply{Error: why} }

// obey does what Voxt says. Only this gives a grant.
func (h *host) obey(o order) reply {
	if subtle.ConstantTimeCompare([]byte(o.Token), []byte(h.token)) != 1 {
		return refused("wrong token")
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	switch {
	case o.Method == "status":
	case !name.MatchString(o.Session):
		return refused("no session")
	case o.Method == "grant":
		for w := range h.works {
			if w.session == o.Session && w.origin == o.Origin && o.Account == h.account {
				w.known, w.until = true, time.Now().Add(grantFor)
				return reply{OK: true}
			}
		}
		return refused("no such page")
	case o.Method == "end":
		for w := range h.works {
			if w.session == o.Session {
				w.until = time.Time{}
			}
		}
	case o.Method == "revoke":
		h.revokeLocked(o.Session)
	default:
		return refused("unknown method")
	}
	return reply{OK: true, Account: h.account}
}

// pass sends a request on if the grants allow it, and waits for its reply.
func (h *host) pass(w *work, r request) reply {
	needsGrant, err := r.check(w.origin)
	if err != nil {
		return refused(err.Error())
	}
	r.ID, r.Session, r.Origin = rand.Text(), w.session, w.origin
	got := make(chan reply, 1)
	h.mu.Lock()
	switch {
	case w.ctx.Err() != nil:
		err = w.ctx.Err()
	case !w.known || needsGrant && !time.Now().Before(w.until):
		err = errors.New("not granted")
	default:
		h.calls[r.ID] = got
		err = writeFrame(h.out, r)
	}
	h.mu.Unlock()
	if err != nil {
		return refused(err.Error())
	}
	timer := time.NewTimer(callWait)
	defer timer.Stop()
	select {
	case r := <-got:
		r.ID = ""
		return r
	case <-w.ctx.Done():
	case <-timer.C:
	}
	h.mu.Lock()
	delete(h.calls, r.ID)
	h.mu.Unlock()
	return refused("no answer")
}

func (h *host) revoke(session string) {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.revokeLocked(session)
}

// revokeLocked ends the work of a session, "" for all.
func (h *host) revokeLocked(session string) {
	for w := range h.works {
		if session == "" || w.session == session {
			h.dropLocked(w)
		}
	}
}

func (h *host) drop(w *work) {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.dropLocked(w)
}

// dropLocked ends a connection and has the extension close its page.
func (h *host) dropLocked(w *work) {
	if !h.works[w] {
		return
	}
	delete(h.works, w)
	w.cancel()
	w.conn.Close()
	// If Chrome is gone, so is the page's owner.
	_ = writeFrame(h.out, request{ID: rand.Text(), Session: w.session, Origin: w.origin, Action: "close"})
}

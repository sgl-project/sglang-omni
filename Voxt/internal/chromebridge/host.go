//go:build darwin || linux

package chromebridge

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net"
	"os"
	"path/filepath"
	"syscall"
	"time"
)

// Listen in a per-user directory and keep its advisory lock until shutdown.
// A second browser profile must never replace the first one's live socket.
func listen(dir string) (*net.UnixListener, *os.File, error) {
	if !filepath.IsAbs(dir) || filepath.Clean(dir) != dir {
		return nil, nil, invalid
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
	path := filepath.Join(dir, "bridge.sock")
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
	home, err := os.UserHomeDir()
	if err != nil || !filepath.IsAbs(home) || home == "/" {
		return errors.New("missing user directory")
	}
	ln, lock, err := listen(filepath.Join(home, "Library", "Application Support", "Voxt", "ChromeBridge"))
	if err != nil {
		return err
	}
	defer lock.Close()
	defer ln.Close()
	return serve(ln, in, out)
}

func serve(ln net.Listener, in io.Reader, out io.Writer) error {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	incoming := make(chan net.Conn)
	failed := make(chan error, 1)
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				failed <- err
				return
			}
			select {
			case incoming <- c:
			case <-ctx.Done():
				c.Close()
				return
			}
		}
	}()
	chrome := make(chan reply)
	go func() {
		defer close(chrome)
		for {
			r, err := readReply(in)
			if err != nil {
				return
			}
			select {
			case chrome <- r:
			case <-ctx.Done():
				return
			}
		}
	}()
	var client net.Conn
	var lines <-chan []byte
	var stopRead context.CancelFunc
	var session, host, pendingHost string
	var pending request
	var expiry <-chan time.Time
	end := func() error {
		stopRead()
		client.Close()
		client, lines, expiry = nil, nil, nil
		prior := session
		session, host = "", ""
		closing := pending.Action == "close"
		pending = request{}
		if prior != "" && !closing {
			return writeRequest(out, request{ID: requestID(), Session: prior, Action: "close"})
		}
		return nil
	}
	defer func() {
		if client != nil {
			stopRead()
			client.Close()
		}
	}()
	for {
		select {
		case err := <-failed:
			return err
		case c := <-incoming:
			if client != nil {
				c.Close()
				continue
			}
			client = c
			taskContext, stop := context.WithCancel(ctx)
			stopRead = stop
			lines = readLines(taskContext, c)
			expiry = time.After(5 * time.Second)
		case <-expiry:
			if err := end(); err != nil {
				return err
			}
		case data, ok := <-lines:
			req, origin, err := parse(data)
			if !ok || err != nil || pending.ID != "" || session == "" && req.Action != "open" ||
				session != "" && req.Session != session || req.Action == "read" && host != origin {
				if err := end(); err != nil {
					return err
				}
				continue
			}
			pending = req
			pendingHost = origin
			session = req.Session
			if req.Action == "open" {
				host = ""
			}
			if err := writeRequest(out, req); err != nil {
				return err
			}
			expiry = time.After(75 * time.Second)
		case response, ok := <-chrome:
			if !ok {
				return nil
			}
			if client == nil || pending.ID != response.ID || session != response.Session {
				continue
			}
			if pending.Action == "open" && response.OK {
				host = pendingHost
			}
			if err := client.SetWriteDeadline(time.Now().Add(2 * time.Second)); err != nil {
				return err
			}
			encoder := json.NewEncoder(client)
			encoder.SetEscapeHTML(false)
			if err := encoder.Encode(response); err != nil || pending.Action == "close" {
				if err := end(); err != nil {
					return err
				}
				continue
			}
			pending = request{}
			expiry = time.After(5 * time.Minute)
		}
	}
}

func readLines(ctx context.Context, c net.Conn) <-chan []byte {
	lines := make(chan []byte)
	go func() {
		defer close(lines)
		reader := bufio.NewReaderSize(c, maxRequest)
		for {
			data, err := reader.ReadSlice('\n')
			if err != nil {
				return
			}
			line := append([]byte(nil), data...)
			select {
			case lines <- line:
			case <-ctx.Done():
				return
			}
		}
	}()
	return lines
}

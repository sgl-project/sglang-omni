package harness

import (
	"crypto/rand"
	"encoding/json"
	"errors"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"golang.org/x/sys/windows"
)

// The PID exists only for connectPlugin's server check. Never acquire a
// process handle, start a program, or let a failed send kill a process.
type factsJob struct {
	processJob
	p    *process
	once sync.Once
}

func (j *factsJob) terminate() {
	j.once.Do(func() {
		_ = j.p.conn.read(strings.NewReader(""), nil)
		close(j.p.exited)
	})
}

func (f *factsSession) startPlugin() {
	f.startPipe(uint32(os.Getpid()))
}

func (f *factsSession) startPipe(client uint32) {
	t := f.t
	dir := t.TempDir()
	auth := pipeAuth{Path: `\\.\pipe\voxt-dsh-` + rand.Text(), Token: rand.Text()}
	name, err := windows.UTF16PtrFromString(auth.Path)
	if err != nil {
		t.Fatal(err)
	}
	h, err := windows.CreateNamedPipe(name, windows.PIPE_ACCESS_DUPLEX|windows.FILE_FLAG_FIRST_PIPE_INSTANCE,
		windows.PIPE_REJECT_REMOTE_CLIENTS, 1, 4096, 4096, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	file := os.NewFile(uintptr(h), auth.Path)
	t.Cleanup(func() { _ = file.Close() })
	data, err := json.Marshal(auth)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "pipe.json"), data, 0600); err != nil {
		t.Fatal(err)
	}
	p := &process{conn: newConn(&f.out), dir: dir, cmd: &exec.Cmd{Process: &os.Process{Pid: os.Getpid()}},
		exited: make(chan struct{}), stdin: io.NopCloser(strings.NewReader(""))}
	p.job = &factsJob{p: p}
	f.s.p = p
	done := make(chan struct{})
	stop := make(chan struct{})
	t.Cleanup(func() {
		close(stop)
		deadline := time.After(2 * time.Second)
		// Also cover the interval between checking stop and entering ConnectNamedPipe.
		for {
			_ = windows.CancelIoEx(h, nil)
			select {
			case <-done:
				return
			case <-deadline:
				t.Fatal("test pipe did not stop")
			case <-time.After(time.Millisecond):
			}
		}
	})
	go func() {
		defer close(done)
		for {
			select {
			case <-stop:
				return
			default:
			}
			err := windows.ConnectNamedPipe(h, nil)
			if errors.Is(err, windows.ERROR_NO_DATA) {
				// A client rejecting this server's PID may have left already.
				_ = windows.DisconnectNamedPipe(h)
				continue
			}
			if err != nil && !errors.Is(err, windows.ERROR_PIPE_CONNECTED) {
				if !errors.Is(err, windows.ERROR_OPERATION_ABORTED) {
					t.Errorf("connect test pipe: %v", err)
				}
				return
			}
			var pid uint32
			if windows.GetNamedPipeClientProcessId(h, &pid) == nil && pid == client {
				f.respond(file, auth.Token)
				_ = windows.FlushFileBuffers(h)
			}
			_ = windows.DisconnectNamedPipe(h)
		}
	}()
}

func TestFactsPipeIdentity(t *testing.T) {
	t.Run("nonce", func(t *testing.T) {
		f := newFactsSession(t, Config{})
		path := filepath.Join(f.s.p.dir, "pipe.json")
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		var auth pipeAuth
		if err = json.Unmarshal(data, &auth); err != nil {
			t.Fatal(err)
		}
		auth.Token = "wrong-" + auth.Token
		data, err = json.Marshal(auth)
		if err != nil {
			t.Fatal(err)
		}
		if err = os.WriteFile(path, data, 0600); err != nil {
			t.Fatal(err)
		}
		got, err := f.s.p.plugin(time.Second, "more", "", "")
		if err != nil || got.OK || len(f.said("more")) != 0 {
			t.Fatal("wrong nonce was not rejected by the test plugin")
		}
		// Follow-up delivery failure used to panic while terminating the fake.
		f.s.tell(request{words: "synthetic follow-up"})
		if got := f.s.Snapshot(); got.State != Failed || got.Reason != ReasonFollowUp || f.s.p != nil || len(f.said("steer")) != 0 {
			t.Fatal("unverified follow-up did not fail closed")
		}
	})
	t.Run("server", func(t *testing.T) {
		f := newFactsSession(t, Config{})
		f.s.p.cmd.Process.Pid = 0
		if _, err := f.s.p.plugin(time.Second, "more", "", ""); !errors.Is(err, os.ErrPermission) || len(f.said("more")) != 0 {
			t.Fatal("wrong server PID accepted")
		}
	})
	t.Run("client", func(t *testing.T) {
		f := &factsSession{t: t, s: New(Config{})}
		f.startPipe(0)
		if _, err := f.s.p.plugin(time.Second, "more", "", ""); err == nil || len(f.said("more")) != 0 {
			t.Fatal("wrong client PID accepted")
		}
	})
}

func TestWindowsDocumentTaskRejectsComputerRequests(t *testing.T) {
	f := newFactsSession(t, Config{ID: "main", Bare: true, Approve: true})
	f.ask("main", "one", "voxt_browser", `{"action":"open","url":"https://a.example.org/x"}`, openFacts(siteA, true))
	if len(f.s.Snapshot().Asks) != 0 || !strings.Contains(f.out.String(), "rejected") {
		t.Fatal("a Windows document task admitted a browser request")
	}
	f.ask("main", "two", "voxt_computer", `{"app":"com.apple.Notes","action":"read"}`, "voxt-action")
	if len(f.s.Snapshot().Asks) != 0 || !strings.Contains(f.out.String(), "rejected") || len(f.said("why")) != 2 {
		t.Fatal("a Windows document task admitted a computer request or lost a refusal")
	}
}

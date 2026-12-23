//go:build !windows

package harness

import (
	"context"
	"os"
	"path/filepath"
	"syscall"
	"testing"
	"time"
)

func TestCloseDuringRuntimeVerification(t *testing.T) {
	checkCloseVerification(t, false)
}

func TestCloseDuringWarmVerification(t *testing.T) {
	checkCloseVerification(t, true)
}

func checkCloseVerification(t *testing.T, warm bool) {
	t.Helper()
	started := make(chan struct{})
	release := make(chan struct{})
	s := fake(t, func(c *Config) {
		c.Verify = func(ctx context.Context, _ string) error {
			close(started)
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-release:
				return nil
			}
		}
	})
	defer close(release)
	if warm {
		s.Start()
	} else {
		say(t, s, "work")
	}
	<-started
	done := make(chan struct{})
	go func() { s.Close(); close(done) }()
	select {
	case <-done:
		if n := s.Snapshot(); n.ID != "" || n.State.Busy() || !warm && n.State != Stopped {
			t.Fatalf("runtime started on close: %+v", n)
		}
	case <-time.After(2 * time.Second):
		t.Error("close waited for runtime verification instead of cancelling it")
	}
}

func TestCloseWithApprovalQueued(t *testing.T) {
	s := fake(t, func(c *Config) { c.Approve = true })
	path := filepath.Join(t.TempDir(), "pending.txt")
	if err := os.WriteFile(path, []byte("pending"), 0600); err != nil {
		t.Fatal(err)
	}
	say(t, s, "permit "+path)
	ask := until(t, s, "permission", func(n Snapshot) bool { return n.State == Asking }).Asks[0].ID
	gate, entered := make(chan struct{}), make(chan struct{})
	s.do(func() { close(entered); <-gate })
	<-entered
	if err := s.Allow(ask, true); err != nil {
		close(gate)
		t.Fatal(err)
	}
	done := s.beginClose()
	close(gate)
	<-done
	if _, err := os.Stat(filepath.Join(s.cfg.Dir, ".trash")); !os.IsNotExist(err) {
		t.Error("queued approval reached the backup step during shutdown")
	}
	if n := s.Snapshot(); n.State != Stopped || len(n.Asks) != 0 {
		t.Fatalf("still pending: %+v", n)
	}
}

func TestShutdownWithLiveCommand(t *testing.T) {
	s, pid := isolatedCommand(t)
	s.mu.Lock()
	p := s.started
	s.mu.Unlock()
	s.Close()
	if n := s.Snapshot(); n.State != Stopped || n.Background != 0 || len(n.Asks) != 0 {
		t.Fatalf("bad final state: %+v", n)
	}
	if syscall.Kill(pid, 0) != syscall.ESRCH || p.left() {
		t.Error("service or command still running")
	}
}

func TestCloseBeforeWarmStart(t *testing.T) {
	s := fake(t, func(c *Config) {
		c.Verify = func(context.Context, string) error {
			t.Error("queued warm start ran during shutdown")
			return context.Canceled
		}
	})
	gate, entered := make(chan struct{}), make(chan struct{})
	s.do(func() { close(entered); <-gate })
	<-entered
	s.Start()
	done := s.beginClose()
	s.Start() // A shortcut during shutdown must not queue a new warm start.
	err := s.Say("too late", "")
	close(gate)
	<-done
	s.wait(func() {}) // Drain any work queued after the close.
	if err != ErrStopping {
		t.Fatalf("accepted a task while closing: %v", err)
	}
}

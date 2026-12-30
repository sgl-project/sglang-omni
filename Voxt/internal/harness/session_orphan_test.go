package harness

import (
	"strconv"
	"syscall"
	"testing"
	"time"
)

// The shell runs in a separate session and has no visible environment marker.
func isolatedCommand(t *testing.T) (*Session, int) {
	t.Helper()
	s := fake(t)
	say(t, s, "serve")
	until(t, s, "earlier service", rested)
	say(t, s, "serve isolated")
	n := until(t, s, "running", working)
	pid, err := strconv.Atoi(n.Said[0].Text)
	if err != nil || pid <= 1 {
		t.Fatal("missing pid")
	}
	if sid, err := sessionID(pid); err != nil || !isolated(pid, sid) {
		t.Fatal("not a separate session")
	}
	t.Cleanup(func() {
		if sid, err := sessionID(pid); err == nil && isolated(pid, sid) {
			_ = signal(pid, syscall.SIGKILL)
		}
	})
	return s, pid
}

func TestStopHungParentWithSystemCommand(t *testing.T) {
	s, pid := isolatedCommand(t)
	s.mu.Lock()
	err := suspend(s.started.cmd.Process.Pid)
	s.mu.Unlock()
	if err != nil {
		t.Fatal(err)
	}
	s.Stop()
	n := until(t, s, "stop", rested)
	if n.State != Stopped || running(pid) {
		t.Errorf("state %q, command still running: %t", n.State, running(pid))
	}
	if !s.InUse() {
		t.Error("lost earlier service")
	}
}

func TestStopWhileWaitingForRuntime(t *testing.T) {
	s, pid := isolatedCommand(t)
	release := make(chan struct{})
	s.do(func() { <-release })
	s.Stop()
	waitForCommand(t, func() bool { return !running(pid) })
	if running(pid) || s.Snapshot().State != Stopping {
		t.Error("command must stop before the runtime replies, without reporting success yet")
	}
	close(release)
	if until(t, s, "stop", rested).State != Stopped || !s.InUse() {
		t.Error("expected only the earlier service to survive")
	}
}

func TestRuntimeCrashWithSystemCommand(t *testing.T) {
	s, pid := isolatedCommand(t)
	s.mu.Lock()
	p := s.started
	s.mu.Unlock()
	waitForCommand(t, func() bool {
		all := p.observed.Load()
		return all != nil && isolated(pid, (*all)[pid].session)
	})
	if err := p.cmd.Process.Kill(); err != nil {
		t.Fatal(err)
	}
	if until(t, s, "failure", rested).State != Failed || running(pid) {
		t.Error("command survived runtime failure")
	}
	if s.InUse() {
		t.Error("a crashed session left a service behind")
	}
}

func waitForCommand(t *testing.T, ready func() bool) {
	t.Helper()
	tick := time.NewTicker(20 * time.Millisecond)
	defer tick.Stop()
	deadline := time.After(2 * time.Second)
	for !ready() {
		select {
		case <-tick.C:
		case <-deadline:
			t.Error("command state did not change in time")
			return
		}
	}
}

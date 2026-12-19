package harness

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"slices"
	"strings"
	"syscall"
	"testing"
)

func TestStopOneService(t *testing.T) {
	s := fake(t)
	list := func(n int) []Service {
		t.Helper()
		got, err := s.Services()
		if err != nil || len(got) != n {
			t.Fatalf("want %d services, got %v (%v)", n, got, err)
		}
		return got
	}
	say(t, s, "serve")
	until(t, s, "first service", rested)
	first := list(1)[0]
	if first.Name == "" || strings.ContainsAny(first.Name, "/ =") {
		t.Fatalf("expected just the executable name, got %q", first.Name)
	}
	say(t, s, "serve")
	until(t, s, "second service", rested)
	both := list(2)
	if !slices.Contains(both, first) {
		t.Fatal("lost the first service")
	}
	if fake(t).StopService(first) == nil {
		t.Fatal("accepted another conversation's service")
	}
	stale := first
	stale.start = "earlier"
	_ = s.StopService(stale)
	if !slices.Equal(list(2), both) {
		t.Fatal("a stale card stopped a live process")
	}
	say(t, s, "work")
	until(t, s, "working", working)
	if s.StopService(first) == nil {
		t.Fatal("accepted a service stop while a turn was running")
	}
	s.Stop()
	until(t, s, "stopped", rested)
	if err := s.StopService(first); err != nil || syscall.Kill(first.PID, 0) != syscall.ESRCH {
		t.Fatalf("first service did not stop: %v", err)
	}
	second := list(1)[0]
	if second == first || !slices.Contains(both, second) || syscall.Kill(second.PID, 0) != nil {
		t.Fatal("lost the other service")
	}
	say(t, s, "recall")
	if !strings.Contains(until(t, s, "conversation", rested).Result, "serve") {
		t.Fatal("lost the conversation")
	}
	if err := s.StopService(second); err != nil || s.InUse() {
		t.Fatalf("second service did not stop: %v", err)
	}
}

func TestServiceWorkers(t *testing.T) {
	server := child{parent: 2, session: 2, group: 2, start: "a"}
	worker := child{parent: 10, session: 2, group: 2, start: "b"}
	all := children{10: server, 11: server, 12: worker}
	tree := all.subtree(children{10: server})
	if len(tree) != 2 || tree[12] != worker {
		t.Fatal("expected only the server and its worker")
	}
	server.start = "reused"
	all[10] = server
	worker.parent = 1
	all[12] = worker
	if got := all.subtree(tree); len(got) != 1 || got[12] != worker {
		t.Fatal("expected only the orphaned worker")
	}
}

func TestMarkedAppInExistingSession(t *testing.T) {
	pid := os.Getpid()
	sid, err := sessionID(pid)
	if err != nil || sid <= 0 {
		t.Fatal("test process has no session")
	}
	p := &process{cmd: &exec.Cmd{Process: &os.Process{Pid: pid + 1}}, dir: "test-marker", existing: map[int]bool{sid: true}}
	line := fmt.Sprintf("%d 1 %d S Wed Dec 16 03:20:00 2026 Editor Editor %stest-marker", pid, pid, startedBy)
	if _, ok := p.scanTable(map[int]bool{}, []byte(line))[pid]; ok {
		t.Fatal("marker alone claimed an unrelated app")
	}
	if _, ok := p.scanTable(map[int]bool{sid: true}, []byte(line))[pid]; !ok {
		t.Fatal("missed owned process")
	}
}

func TestVoiceTurnBaseline(t *testing.T) {
	timeout := fmt.Errorf("check task services: %w", context.DeadlineExceeded)
	for _, tc := range []struct {
		name                string
		aloud               bool
		state               State
		first, second, want error
		calls               int
	}{
		{"transient", true, Working, timeout, nil, nil, 2},
		{"persistent", true, Working, timeout, timeout, timeout, 2},
		{"stopping", true, Stopping, timeout, nil, timeout, 1},
		{"other error", true, Working, context.Canceled, nil, context.Canceled, 1},
		{"desktop", false, Working, timeout, nil, timeout, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := &Session{cfg: Config{Aloud: tc.aloud}, snap: Snapshot{State: tc.state}}
			calls := 0
			got, err := s.turnBaseline(func() (children, error) {
				calls++
				if calls == 1 {
					return nil, tc.first
				}
				if tc.second != nil {
					return nil, tc.second
				}
				return children{42: {start: "existing"}}, nil
			})
			if calls != tc.calls || !errors.Is(err, tc.want) || err == nil && got[42].start != "existing" {
				t.Fatalf("got %v after %d scans: %v", got, calls, err)
			}
		})
	}
}

package harness

import (
	"context"
	"errors"
	"fmt"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"
)

// dsh has a private POSIX session. nohup and a new process group stay in
// it. For programs that start a new session we also check the marker
// inherited from dsh. Neither a shared folder nor a port proves ownership.
type child struct {
	parent, group int
	session       int
	start, name   string
}

type children map[int]child

func (p *process) children() (children, error) {
	return p.scan(make(map[int]bool))
}

// A system process listing can block even after cancellation. The task
// queue must stay responsive while the OS finishes reaping the scanner.
func processTable() ([]byte, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	done := make(chan struct{})
	var out []byte
	var err error
	go func() {
		out, err = exec.CommandContext(ctx, "/bin/ps", psFlags, "-o", "pid=,ppid=,pgid=,state=,lstart=,ucomm=,command=").Output()
		close(done)
	}()
	select {
	case <-done:
		if err != nil && ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return out, err
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// macOS hides the environment of system programs. A marked worker can
// identify its supervisor (e.g. bash) in the same private command session.
// Never extend ownership to a session that predates our first request.
func (p *process) scan(owned map[int]bool) (children, error) {
	out, err := processTable()
	if err != nil {
		return nil, fmt.Errorf("check task services: %w", err)
	}
	return p.scanTable(owned, out), nil
}

func (p *process) scanTable(owned map[int]bool, out []byte) children {
	root := p.cmd.Process.Pid
	// After a forced stop the old service handles can outlive dsh.
	// Never trust the session ID if another process has reused its PID.
	ownSession := true
	select {
	case <-p.exited:
		ownSession = syscall.Kill(root, 0) == syscall.ESRCH
	default:
	}
	marker := " " + startedBy + p.dir
	first := p.existing == nil
	if first {
		p.existing = make(map[int]bool)
	}
	owned[root] = ownSession
	type entry struct {
		pid, sid, parent int
		line             string
	}
	var entries []entry
	for line := range strings.Lines(string(out)) {
		number, rest, _ := strings.Cut(strings.TrimSpace(line), " ")
		pid, _ := strconv.Atoi(number)
		if pid <= 1 || pid == root {
			continue
		}
		sid, err := sessionID(pid)
		if err != nil || sid <= 0 {
			continue
		}
		if first && sid != root {
			p.existing[sid] = true
		}
		marked := strings.Contains(line, marker+" ") || strings.HasSuffix(line, marker)
		if marked && !p.existing[sid] && sid != root {
			owned[sid] = true
		}
		parent, _, _ := strings.Cut(strings.TrimSpace(rest), " ")
		ppid, _ := strconv.Atoi(parent)
		entries = append(entries, entry{pid, sid, ppid, line})
	}
	// A system shell may have neither the dsh session nor a visible marker.
	// Capture its private command session while the parent chain still exists.
	descendant := map[int]bool{root: ownSession}
	for changed := true; changed; {
		changed = false
		for _, e := range entries {
			if descendant[e.parent] && !descendant[e.pid] {
				descendant[e.pid], changed = true, true
				if !p.existing[e.sid] {
					owned[e.sid] = true
				}
			}
		}
	}
	// After a crash the shell can be reparented to launchd. Require the
	// same process, start time and session before trusting a saved session.
	if seen := p.observed.Load(); seen != nil {
		for _, e := range entries {
			if c, ok := (*seen)[e.pid]; ok && c.session == e.sid && !p.existing[e.sid] {
				if f := strings.Fields(e.line); len(f) >= 10 && strings.Join(f[4:9], " ") == c.start {
					owned[e.sid] = true
				}
			}
		}
	}
	found := children{}
	for _, e := range entries {
		// Apps launched via macOS open can inherit the marker in an existing session.
		if !owned[e.sid] {
			continue
		}
		f := strings.Fields(e.line)
		if len(f) < 10 || f[3][0] == 'Z' {
			continue
		}
		group, _ := strconv.Atoi(f[2])
		found[e.pid] = child{e.parent, group, e.sid, strings.Join(f[4:9], " "), filepath.Base(f[9])}
	}
	return found
}

// since excludes services already running before this request, including
// their workers. A worker can outlive the process that started it.
func (all children) since(before children) children {
	protected := make(map[int]bool)
	groups := make(map[int]bool)
	for pid, old := range before {
		if old.group != old.session || old.group == pid {
			groups[old.group] = true
		}
		if all[pid].start == old.start {
			protected[pid] = true
		}
	}
	for changed := true; changed; {
		changed = false
		for pid, c := range all {
			if !protected[pid] && (groups[c.group] || protected[c.parent]) {
				protected[pid], changed = true, true
			}
		}
	}
	for pid := range protected {
		delete(all, pid)
	}
	return all
}

// stopServices runs after the plugin has cancelled jobs. Check ownership
// again before escalating and don't report success until the services exit.
func (p *process) stopServices(before children, by time.Time) error {
	_, err := p.stopKnownServices(before, by, make(map[int]bool))
	return err
}

// Report a cleanup only if we signalled a process and verified its exit.
func (p *process) stopKnownServices(before children, by time.Time, owned map[int]bool) (bool, error) {
	return p.stopMatching(by, owned, func(all children) children { return all.since(before) })
}

func (p *process) stopMatching(by time.Time, owned map[int]bool, selectTree func(children) children) (bool, error) {
	force := time.Now().Add(250 * time.Millisecond)
	sent := children{}
	for {
		all, err := p.scan(owned)
		if err != nil {
			return false, err
		}
		current := selectTree(all)
		if len(current) == 0 {
			return len(sent) != 0, nil
		}
		if time.Now().After(by) {
			return false, fmt.Errorf("%d task services still running", len(current))
		}
		for pid, c := range current {
			sig := syscall.SIGTERM
			if sent[pid].start == c.start {
				if time.Now().Before(force) {
					continue
				}
				sig = syscall.SIGKILL
			}
			if sid, err := sessionID(pid); err != nil || sid != c.session {
				continue // exited or changed ownership since the scan
			}
			if err := syscall.Kill(pid, sig); err == syscall.ESRCH {
				continue
			} else if err != nil {
				return false, fmt.Errorf("stop task service: %w", err)
			}
			sent[pid] = c
		}
		time.Sleep(25 * time.Millisecond)
	}
}

// bash is announced just before it starts. Sample once if the command
// is still running, while we can trace its shell back to dsh.
func (s *Session) observeCommand(id string) {
	p := s.p
	time.AfterFunc(150*time.Millisecond, func() {
		s.do(func() {
			now := s.Snapshot()
			if p != s.p || !now.State.Busy() {
				return
			}
			for _, step := range now.Steps {
				if step.ID == id && !step.Done {
					if all, err := p.children(); err == nil {
						p.observed.Store(&all)
					}
					return
				}
			}
		})
	})
}

// The job queue can be blocked waiting for dsh to acknowledge a request.
// Give cancellation a head start, then stop this request's commands even
// if the queue is still blocked. The queued stop verifies the result.
func (p *process) cancelCommands(by time.Time) func() bool {
	if p == nil || p.baseline.Load() == nil {
		return func() bool { return false }
	}
	before := *p.baseline.Load()
	done := make(chan struct{})
	var cleaned bool
	timer := time.AfterFunc(350*time.Millisecond, func() {
		defer close(done)
		cleaned, _ = p.stopKnownServices(before, by, make(map[int]bool))
	})
	return func() bool {
		if !timer.Stop() {
			<-done
		}
		return cleaned
	}
}

// Service identifies one background program. The card shows only its
// executable name and PID, never its arguments or environment.
type Service struct {
	PID     int
	Name    string
	owner   *process
	session int
	start   string
}

// Services lists roots only. A server and its workers share one button.
func (s *Session) Services() (list []Service, err error) {
	s.wait(func() {
		if s.Snapshot().State.Busy() {
			err = fmt.Errorf("task still running")
			return
		}
		for _, p := range append(s.retired, s.p) {
			if p == nil {
				continue
			}
			all, e := p.children()
			if e != nil {
				list, err = nil, e
				return
			}
			for pid, c := range all {
				if _, worker := all[c.parent]; !worker {
					list = append(list, Service{pid, c.name, p, c.session, c.start})
				}
			}
		}
	})
	slices.SortFunc(list, func(a, b Service) int { return a.PID - b.PID })
	return
}

// StopService leaves the conversation and other services running. A
// stale card must never be able to stop a different program.
func (s *Session) StopService(service Service) (err error) {
	s.wait(func() {
		p := service.owner
		if p == nil || (s.p != p && !slices.Contains(s.retired, p)) {
			err = fmt.Errorf("service does not belong to this task")
			return
		}
		if s.Snapshot().State.Busy() {
			err = fmt.Errorf("task still running")
			return
		}
		known := children{service.PID: {session: service.session, start: service.start}}
		_, err = p.stopMatching(time.Now().Add(closeWait), make(map[int]bool), func(all children) children {
			known = all.subtree(known)
			return known
		})
	})
	return
}

// A worker may be reparented after its supervisor exits. Keep tracking
// it by identity, without including siblings in the same process group.
func (all children) subtree(known children) children {
	selected := children{}
	for pid, old := range known {
		if c, ok := all[pid]; ok && c.session == old.session && c.start == old.start {
			selected[pid] = c
		}
	}
	for changed := true; changed; {
		changed = false
		for pid, c := range all {
			_, worker := selected[c.parent]
			if _, seen := selected[pid]; worker && !seen {
				selected[pid], changed = c, true
			}
		}
	}
	return selected
}

// A busy Mac can miss the process scan deadline when several voice tasks
// start together. Only retry the snapshot, before sending anything to dsh.
func (s *Session) turnBaseline(scan func() (children, error)) (children, error) {
	before, err := scan()
	if s.cfg.Aloud && errors.Is(err, context.DeadlineExceeded) && s.Snapshot().State != Stopping {
		return scan()
	}
	return before, err
}

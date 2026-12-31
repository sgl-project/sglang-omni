//go:build !windows

package harness

import (
	"context"
	"fmt"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
)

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
		ownSession = signal(root, 0) == syscall.ESRCH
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

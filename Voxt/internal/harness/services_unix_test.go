//go:build !windows

package harness

import (
	"fmt"
	"os"
	"os/exec"
	"testing"
)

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

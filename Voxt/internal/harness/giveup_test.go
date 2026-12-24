//go:build !windows

package harness

import (
	"os"
	"os/exec"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness/fakedsh"
)

// A document app opened via Launch Services can inherit the marker but
// stay in the caller's original session. Exercise the hung-runtime path.
func TestGiveUpLeavesMarkedAppRunning(t *testing.T) {
	s := fake(t)
	say(t, s, "serve")
	if snap := until(t, s, "service", rested); snap.State != Waiting {
		t.Fatalf("first turn: %v", snap.Err)
	}
	services, err := s.Services()
	if err != nil || len(services) != 1 {
		t.Fatalf("services: %v %v", services, err)
	}
	p := services[0].owner
	cmd := exec.CommandContext(t.Context(), os.Args[0], os.DevNull)
	cmd.Env = append(os.Environ(), fakedsh.Env+"=1", startedBy+p.dir)
	input, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err = cmd.Start(); err != nil {
		t.Fatal(err)
	}
	s.wait(s.giveUp)
	// The stand-in exits successfully on EOF only if it survived cleanup.
	if err := input.Close(); err != nil {
		t.Error(err)
	}
	if err := cmd.Wait(); err != nil {
		t.Errorf("unrelated app: %v", err)
	}
	if p.left() {
		t.Fatal("runtime still owns a service or its exit could not be confirmed")
	}
}

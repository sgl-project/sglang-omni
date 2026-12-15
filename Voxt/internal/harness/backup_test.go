package harness

import (
	"os"
	"path/filepath"
	"testing"
)

// Use the permission flow, including the actual response seen by the SDK.
func TestApprovedEditBackup(t *testing.T) {
	for _, tc := range []struct {
		name         string
		yes, blocked bool
	}{
		{"refuse", false, false}, {"allow", true, false}, {"unsafe backup folder", true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := fake(t, func(c *Config) { c.Approve = true })
			orig := filepath.Join(t.TempDir(), "notes.txt")
			if err := os.WriteFile(orig, []byte("first"), 0600); err != nil {
				t.Fatal(err)
			}
			trash := filepath.Join(s.cfg.Dir, ".trash")
			if tc.blocked {
				if err := os.Symlink(filepath.Dir(orig), trash); err != nil {
					t.Fatal(err)
				}
			}
			copies := func() []string {
				paths, err := filepath.Glob(filepath.Join(trash, "*", "notes.txt"))
				if err != nil {
					t.Fatal(err)
				}
				return paths
			}
			say(t, s, "permit "+orig)
			a := until(t, s, "permission", func(n Snapshot) bool { return n.State == Asking })
			if len(copies()) != 0 {
				t.Fatal("copied before approval")
			}
			if err := s.Allow(a.Asks[0].ID, tc.yes); err != nil {
				t.Fatal(err)
			}
			got := until(t, s, "answer", rested)
			if tc.blocked {
				if got.State != Failed || len(copies()) != 0 || len(got.Said) == 0 || got.Said[0].Text != "rejected" {
					t.Fatalf("unsafe backup: %+v", got)
				}
			} else if tc.yes {
				if got.Result != "allowed-once" || len(copies()) != 1 {
					t.Fatalf("%q, copies %v", got.Result, copies())
				}
				if b, err := os.ReadFile(copies()[0]); err != nil || string(b) != "first" {
					t.Fatalf("backup %q: %v", b, err)
				}
			} else if got.Result != "rejected" || len(copies()) != 0 {
				t.Fatal("refusal left a copy or allowed the edit")
			}
		})
	}
}

// A click queued just before Stop must not copy a file or let the edit through.
func TestStopWhileApprovalIsQueued(t *testing.T) {
	s := fake(t, func(c *Config) { c.Approve = true })
	path := filepath.Join(t.TempDir(), "pending.txt")
	if err := os.WriteFile(path, []byte("pending"), 0600); err != nil {
		t.Fatal(err)
	}
	say(t, s, "permit "+path)
	ask := until(t, s, "permission", func(n Snapshot) bool { return n.State == Asking }).Asks[0].ID
	gate := make(chan struct{})
	s.do(func() { <-gate })
	first := s.Allow(ask, true)
	second := s.Allow(ask, true)
	s.Stop()
	close(gate)
	if first != nil || second != ErrNoAsk {
		t.Fatalf("two clicks: %v, %v", first, second)
	}
	n := until(t, s, "stopped", rested)
	if _, err := os.Stat(filepath.Join(s.cfg.Dir, ".trash")); !os.IsNotExist(err) || n.State != Stopped || len(n.Said) > 0 {
		t.Fatalf("late approval: %v, %+v", err, n)
	}
}

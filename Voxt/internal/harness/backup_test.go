//go:build !windows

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
			versions := filepath.Join(s.cfg.Home, "Versions")
			if tc.blocked {
				if err := os.Symlink(filepath.Dir(orig), versions); err != nil {
					t.Fatal(err)
				}
			}
			copies := func() []string {
				paths, err := filepath.Glob(filepath.Join(versions, "*", "*", "notes.txt"))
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
				if got.State != Failed || got.Reason != ReasonVersion || got.HasVersions || len(copies()) != 0 || len(got.Said) == 0 || got.Said[0].Text != "rejected" {
					t.Fatalf("unsafe backup: %+v", got)
				}
			} else if tc.yes {
				if !got.HasVersions || got.Result != "allowed-once" || len(copies()) != 1 {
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
	t.Run("allow", func(t *testing.T) { stopQueuedDecision(t, true) })
	t.Run("deny", func(t *testing.T) { stopQueuedDecision(t, false) })
}

func stopQueuedDecision(t *testing.T, allow bool) {
	s := fake(t, func(c *Config) { c.Approve = true })
	path := filepath.Join(t.TempDir(), "pending.txt")
	if err := os.WriteFile(path, []byte("pending"), 0600); err != nil {
		t.Fatal(err)
	}
	say(t, s, "permit "+path)
	ask := until(t, s, "permission", func(n Snapshot) bool { return n.State == Asking }).Asks[0].ID
	gate := make(chan struct{})
	s.do(func() { <-gate })
	first := s.Allow(ask, allow)
	second := s.Allow(ask, true)
	pending := s.Snapshot()
	s.Stop()
	close(gate)
	if pending.State != Working || len(pending.Steps) != 1 || pending.Steps[0].Denied == allow || pending.Steps[0].Done {
		t.Fatalf("decision before SDK reply: %+v", pending)
	}
	if first != nil || second != ErrNoAsk {
		t.Fatalf("two clicks: %v, %v", first, second)
	}
	n := until(t, s, "stopped", rested)
	if _, err := os.Stat(filepath.Join(s.cfg.Home, "Versions")); !os.IsNotExist(err) || n.State != Stopped || len(n.Said) > 0 {
		t.Fatalf("late decision: %v, %+v", err, n)
	}
}

// A warm process must honor the choice on each request. Reopening the
// conversation must find earlier copies without changing the task folder.
func TestFileVersions(t *testing.T) {
	s := fake(t)
	zips := t.TempDir()
	copyFile := func(path, content string) Snapshot {
		t.Helper()
		if err := os.MkdirAll(filepath.Dir(filepath.Join(s.cfg.Dir, path)), 0700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(s.cfg.Dir, path), []byte(content), 0600); err != nil {
			t.Fatal(err)
		}
		if err := s.SayWithBackup("version "+path, "", zips, ""); err != nil {
			t.Fatal(err)
		}
		n := until(t, s, "version", rested)
		if n.Result != "ok" || !n.HasVersions {
			t.Fatalf("write blocked: %+v", n)
		}
		return n
	}
	copyFile("a/report.txt", "first")
	copyFile("a/report.txt", "second")
	n := copyFile("b/report.txt", "other")
	say(t, s, "version a/report.txt")
	if now := until(t, s, "disabled", rested); now.Result != "off" || !now.HasVersions {
		t.Fatalf("disabling backups: %+v", now)
	}
	s.Close()
	s = fake(t, func(c *Config) { c.Dir, c.Home, c.ID = s.cfg.Dir, s.cfg.Home, n.ID })
	say(t, s, "version a/report.txt")
	if !until(t, s, "resumed", rested).HasVersions {
		t.Fatal("lost versions on restart")
	}
	dir, err := VersionDir(s.cfg.Home, n.ID)
	if err != nil || dir != filepath.Join(s.cfg.Home, "Versions", n.ID) {
		t.Fatalf("versions %q: %v", dir, err)
	}
	copies, err := filepath.Glob(filepath.Join(dir, "*", "report.txt"))
	if err != nil || len(copies) != 3 {
		t.Fatalf("copies %v: %v", copies, err)
	}
	want := map[string]bool{"first": true, "second": true, "other": true}
	for _, path := range copies {
		b, err := os.ReadFile(path)
		if err != nil || !want[string(b)] {
			t.Fatalf("unexpected version %q: %v", b, err)
		}
		delete(want, string(b))
	}
	archives(t, zips, 3)
}

func TestVersionFailureBlocksEdit(t *testing.T) {
	s := fake(t, func(c *Config) { c.BackupDir = t.TempDir() })
	if err := os.WriteFile(filepath.Join(s.cfg.Dir, "report"), []byte("original"), 0600); err != nil {
		t.Fatal(err)
	}
	// Another conversation already used the version allowance.
	other := filepath.Join(s.cfg.Home, "Versions", "other")
	if err := os.MkdirAll(other, 0700); err != nil {
		t.Fatal(err)
	}
	old := filepath.Join(other, "old")
	if err := os.WriteFile(old, nil, 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(old, 1<<30); err != nil {
		t.Fatal(err)
	}
	say(t, s, "version report")
	n := until(t, s, "refusal", rested)
	if n.State != Failed || n.Reason != ReasonVersion || n.HasVersions || len(n.Said) != 1 || n.Said[0].Text != "deny" {
		t.Fatalf("unsafe edit: %+v", n)
	}
	if _, err := VersionDir(s.cfg.Home, n.ID); err == nil {
		t.Fatal("partial copy remained")
	}
	if st, err := os.Stat(old); err != nil || st.Size() != 1<<30 {
		t.Fatal("earlier copy changed")
	}
}

func TestVersionPaths(t *testing.T) {
	s := fake(t, func(c *Config) { c.ID = "valid" })
	for _, id := range []string{"", ".", "..", "../other", "a/b", "/outside"} {
		if _, err := VersionDir(s.cfg.Home, id); err == nil {
			t.Fatalf("accepted session %q", id)
		}
	}
	outside := t.TempDir()
	secret := filepath.Join(outside, "private")
	if err := os.WriteFile(secret, []byte("outside"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(secret, filepath.Join(s.cfg.Dir, "link")); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{"link", "../private", secret, "."} {
		if err := s.backupLocal(path); err == nil {
			t.Fatalf("accepted path %q", path)
		}
	}
	if err := os.Mkdir(filepath.Join(s.cfg.Home, "Versions"), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(s.cfg.Home, "Versions", "valid")); err != nil {
		t.Fatal(err)
	}
	if _, err := VersionDir(s.cfg.Home, "valid"); err == nil {
		t.Fatal("revealed session link")
	}
}

func TestApprovedPathCannotRedirectBackup(t *testing.T) {
	cfg := Config{Dir: t.TempDir(), Command: []string{"/usr/bin/sandbox-exec"}}
	outside := t.TempDir()
	for _, dir := range []string{cfg.Dir, outside} {
		if err := os.WriteFile(filepath.Join(dir, "note"), []byte("test"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Symlink(outside, filepath.Join(cfg.Dir, "link")); err != nil {
		t.Fatal(err)
	}
	for _, confined := range []bool{true, false} {
		if !confined {
			cfg.Command = nil
		}
		for _, dir := range []string{outside, filepath.Join(cfg.Dir, "link"), cfg.Dir} {
			f, err := cfg.openOriginal(filepath.Join(dir, "note"))
			if f != nil {
				f.Close()
			}
			want := dir == cfg.Dir || (!confined && dir == outside)
			if (err == nil) != want {
				t.Errorf("confined=%t %s: %v", confined, dir, err)
			}
		}
	}
}

func TestUnclearEditPathRejectedBeforeApproval(t *testing.T) {
	for _, path := range []string{"notes.txt", "/tmp/../notes.txt"} {
		s := fake(t, func(c *Config) { c.Approve = true })
		say(t, s, "permit "+path)
		n := until(t, s, "path rejection", func(n Snapshot) bool { return rested(n) || n.State == Asking })
		if n.State != Failed || n.Reason != ReasonPath || len(n.Asks) != 0 || n.HasVersions || len(n.Said) != 1 || n.Said[0].Text != "rejected" {
			t.Fatalf("%s: %+v", path, n)
		}
	}
}

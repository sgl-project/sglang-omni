package main

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/transfer"
)

type removableCredential struct {
	testTransferCredential
	locked bool
}

func (s *removableCredential) Delete() error {
	if s.locked {
		return errors.New("test keychain is locked")
	}
	return s.testTransferCredential.Delete()
}

func TestSettingsTransferStopFailures(t *testing.T) {
	a, _, _ := newTestApp(t)
	key := &removableCredential{}
	old := transferSecret
	transferSecret = func(string) transferCredential { return key }
	t.Cleanup(func() { transferSecret = old })
	x := &a.transferUI
	db := a.transferPath()
	command := func(op string) { a.manageTransfer(settingsTransferIntent{Op: op}) }
	enable := func() {
		t.Helper()
		x.config = transfer.PreferencesFile{Folder: t.TempDir(), Sections: []string{transfer.Prompts}, Mode: transfer.Both}
		a.manageTransfer(settingsTransferIntent{Op: "enable", Password: "synthetic-test"})
		command("confirm")
		if !x.config.Enabled || key.value == "" {
			t.Fatal(x.status)
		}
	}
	restart := func() {
		a.stopTransferWatch()
		a.transferUI = transferController{}
		a.loadTransferPreferences()
	}
	off := func() {
		t.Helper()
		p, err := transfer.LoadPreferences(db)
		if err != nil || p.Enabled || p.Account != "" || x.config.Enabled || x.warning || len(x.password) != 0 || key.value != "" {
			t.Fatalf("sync stop was incomplete: %v, %s", err, x.status)
		}
	}
	// Make saving fail on both Windows and Unix without altering system permissions.
	blockSave := func() func() {
		t.Helper()
		p := filepath.Join(filepath.Dir(db), ".voxt-sync", "preferences")
		if err := os.Rename(p, p+".saved"); err != nil {
			t.Fatal(err)
		}
		if err := os.Mkdir(p, 0700); err != nil {
			t.Fatal(err)
		}
		return func() {
			if err := os.Remove(p); err != nil {
				t.Fatal(err)
			}
			if err := os.Rename(p+".saved", p); err != nil {
				t.Fatal(err)
			}
		}
	}
	enable()
	release := blockSave()
	command("stop")
	release()
	if !x.config.Enabled || !x.warning || len(x.password) != 0 || key.value != "" {
		t.Fatal("failed save must keep the pending decision visible and revoke the password", x.status)
	}
	command("close")
	command("open")
	if !a.transferViewState().Warning {
		t.Fatal("lost the pending warning")
	}
	a.transferTick()
	if x.queued || x.busy || x.draft != nil {
		t.Fatal("resumed while paused")
	}
	restart()
	off()

	enable()
	key.locked = true
	command("stop")
	if x.config.Enabled || !x.warning || key.value == "" {
		t.Fatal("credential removal must be retriable", x.status)
	}
	p, err := transfer.LoadPreferences(db)
	if err != nil || p.Enabled || p.Account == "" {
		t.Fatal(err, "expected disabled preferences and pending cleanup")
	}
	key.locked = false
	restart()
	off()

	enable()
	key.locked = true
	release = blockSave()
	command("stop")
	release()
	if !x.warning || !x.config.Enabled || !strings.Contains(x.status, "restart") {
		t.Fatal("restart risk omitted", x.status)
	}
	restart()
	if x.config.Enabled || !x.warning || len(x.password) != 0 || !a.transferViewState().RetryStop {
		t.Fatal("startup must respect the emergency pause", x.status)
	}
	key.locked = false
	command("stop")
	off()
	restart()
	off()
	enable()
	restart()
	if !x.config.Enabled || len(x.password) == 0 {
		t.Fatal("old pause blocked a newly enabled account", x.status)
	}
	command("stop")
	off()
}

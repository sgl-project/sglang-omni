package main

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap/snaptest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

func TestTaskRunsPathThroughAlias(t *testing.T) {
	home := t.TempDir()
	alias := filepath.Join(t.TempDir(), "other")
	if err := snaptest.LinkDir(home, alias); err != nil {
		t.Fatal(err)
	}
	if !taskRunsPath(filepath.Join(alias, ".zshrc"), "", home) {
		t.Fatal("the parent alias of a new startup file must be resolved")
	}
	if runtime.GOOS == "windows" {
		for _, path := range []string{"AppData/Roaming/Microsoft/Windows/Start Menu/Programs/Startup/test.txt", "Documents/PowerShell/Profile.ps1", "x.bat", "Downloads/Run.exe", "sub/.git/CONFIG"} {
			if !taskRunsPath(filepath.Join(home, path), home, home) {
				t.Errorf("no warning for %q", path)
			}
		}
	}
}

func TestTaskPanelTiedClocks(t *testing.T) {
	r := newPanelRig(t)
	first, second := r.begin("one"), r.begin("two")
	end := time.Date(2026, 12, 29, 0, 0, 0, 0, time.UTC)
	for _, item := range []*taskItem{second, first} {
		r.change(item, func(s *harness.Snapshot) {
			s.State, s.Ended = harness.Waiting, end
		})
		frames(r.tt)
		if got := r.a.taskListening(); got != item.id {
			t.Fatalf("tied results targeted %q instead of %q", got, item.id)
		}
	}
}

func TestTaskPathSafeAfterExtensionChange(t *testing.T) {
	path := filepath.Join(t.TempDir(), "report.txt")
	if err := os.WriteFile(path, []byte("text"), 0600); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if !taskOpenable("report.txt", info) || taskOpenable("report.command", info) {
		t.Fatal("unexpected document eligibility")
	}
}

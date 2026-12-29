package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap/snaptest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

func taskWriteExample(t *testing.T, home, name, content string) string {
	t.Helper()
	raw, err := json.Marshal(map[string]string{"file_path": filepath.Join(home, name), "content": content})
	if err != nil {
		t.Fatal(err)
	}
	return string(raw)
}

func TestTaskDocumentPaths(t *testing.T) {
	for _, name := range []string{"program.exe", "RUN.BAT", "payload.ps1", "click.lnk", "download.url",
		"photo.jpg.exe", "notes.pdf:script.cmd", "foo.reg", "pkg.MSI", "readme.txt ", "bin", "script", "template.dotm"} {
		if windowsDocumentPath(name) {
			t.Errorf("%s can be launched as a document", name)
		}
	}
	for _, name := range []string{"备份/草稿.txt", "Photo.PNG", "words.DOCX", "2026.12.csv", "book.pdf", "speech.wav"} {
		if !windowsDocumentPath(name) {
			t.Errorf("%s cannot be opened", name)
		}
	}
}

func TestTaskFolderDoesNotAcceptHomeAlias(t *testing.T) {
	home := t.TempDir()
	alias := filepath.Join(t.TempDir(), "other")
	if err := snaptest.LinkDir(home, alias); err != nil {
		t.Fatal(err)
	}
	if p := taskSendProblem(alias, "", home); p == nil || p.Action != taskFixFolder {
		t.Errorf("allowed the entire user folder via an alias: %+v", p)
	}
	if !taskRunsPath(filepath.Join(alias, ".zshrc"), "", home) {
		t.Fatal("the parent alias of a new startup file must be resolved")
	}
	if runtime.GOOS == "windows" {
		if !taskFolderAllowed("D:/Project", "C:/Users/Example") || taskFolderAllowed("D:/", "C:/Users/Example") {
			t.Fatal("Windows task folder volume test")
		}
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

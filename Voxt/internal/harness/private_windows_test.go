package harness

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestPrivateTaskPaths(t *testing.T) {
	home := t.TempDir()
	setHome(t, home)
	for _, ask := range []bool{false, true} {
		dir, _, err := pluginDir(Config{Approve: ask}, "")
		if err != nil {
			t.Fatal(err)
		}
		defer os.RemoveAll(dir)
		var paths []string
		data, err := os.ReadFile(filepath.Join(dir, "private.json"))
		if err != nil || json.Unmarshal(data, &paths) != nil {
			t.Fatal(err)
		}
		for _, name := range []string{`AppData\Local\Google\Chrome`, `AppData\Local\Microsoft\Edge`, `AppData\Roaming\Mozilla\Firefox`, `AppData\Local\Voxt\TaskBrowser`, `AppData\Roaming\Microsoft\Credentials`, ".ssh"} {
			want, _ := filepath.EvalSymlinks(home)
			if !strings.Contains(strings.Join(paths, "\n"), filepath.Join(want, name)) {
				t.Errorf("missing %s with approval %t", name, ask)
			}
		}
	}
}

func TestPrivateTaskBackups(t *testing.T) {
	home := t.TempDir()
	setHome(t, home)
	dir := filepath.Join(home, "AppData", "Local", "Google", "Chrome", "User Data", "Default")
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "sample"), []byte("fixture"), 0600); err != nil {
		t.Fatal(err)
	}
	alias := filepath.Join(t.TempDir(), "alias")
	if err := symlink(t, dir, alias); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{dir, alias, strings.ToUpper(dir), filepath.Join(home, "AppData", "Local", "Google")} {
		s := New(Config{Dir: path, Home: t.TempDir()})
		if err := s.saveFolder(t.TempDir()); !errors.Is(err, os.ErrPermission) {
			t.Fatalf("snapshot of %s: %v", path, err)
		}
	}
	s := New(Config{Dir: alias, Home: t.TempDir()})
	if err := s.backupLocal("sample"); !errors.Is(err, os.ErrPermission) {
		t.Fatalf("version: %v", err)
	}
	sibling := filepath.Join(home, ".ssh-project")
	if err := os.Mkdir(sibling, 0700); err != nil {
		t.Fatal(err)
	}
	if err := checkBackupPath(sibling, true); err != nil {
		t.Fatal(err)
	}
}

package harness

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestPrivateTaskPaths(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	for _, ask := range []bool{false, true} {
		dir, _, err := pluginDir(Config{Approve: ask}, "")
		if err != nil {
			t.Fatal(err)
		}
		defer os.RemoveAll(dir)
		data, err := os.ReadFile(filepath.Join(dir, "private.json"))
		if err != nil {
			t.Fatal(err)
		}
		for _, name := range []string{"Library/Application Support/Google/Chrome", "Library/Caches/Google/Chrome", "Library/Application Support/Voxt/ChromeBridge", "Library/Application Support/Voxt/TaskBrowser", "Library/Keychains", ".ssh"} {
			if !strings.Contains(string(data), "/"+name+`"`) {
				t.Errorf("missing %s with approval %t", name, ask)
			}
		}
	}
	t.Setenv("HOME", "")
	if _, _, err := pluginDir(Config{}, ""); err == nil {
		t.Fatal("started without a home directory")
	}
}

func TestPrivateTaskBackups(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	dir := filepath.Join(home, "Library", "Caches", "Google", "Chrome", "Default")
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "sample"), []byte("fixture"), 0600); err != nil {
		t.Fatal(err)
	}
	alias := filepath.Join(t.TempDir(), "alias")
	if err := os.Symlink(dir, alias); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{dir, alias, filepath.Join(home, "Library", "Caches")} {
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

func TestPrivateDataVolume(t *testing.T) {
	home, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("HOME", home)
	for _, browser := range []string{"Google/Chrome for Testing", "Microsoft Edge Beta", "BraveSoftware/Brave-Browser-Nightly", "Vivaldi", "com.operasoftware.Opera"} {
		path := filepath.Join(home, "Library/Application Support", browser)
		if err := os.MkdirAll(path, 0700); err != nil {
			t.Fatal(err)
		}
		for _, p := range []string{path, "/System/Volumes/Data" + path} {
			if err := checkBackupPath(p, true); !errors.Is(err, os.ErrPermission) {
				t.Errorf("unprotected %s: %v", p, err)
			}
		}
	}
}

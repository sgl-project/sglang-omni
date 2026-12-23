package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestTaskMailProfile(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	a.homeDir = t.TempDir()
	a.setTaskComputer(true)
	if a.taskMailRoot() != "" {
		t.Fatal("profile enabled by default")
	}
	a.setMailProfile(true)
	root := a.taskMailRoot()
	if root == "" || !a.tasksSettingsModel().MailProfile {
		t.Fatal("profile not enabled")
	}
	item := send(t, a, tt, "check mailbox")
	if (*runs)[0].cfg.MailRoot != root {
		t.Fatal("wrong profile root")
	}
	a.setMailProfile(false)
	if a.taskMailRoot() != root {
		t.Fatal("changed profile mid-turn")
	}
	answer(a, item, "done")
	a.setMailProfile(false)
	if a.taskMailRoot() != "" {
		t.Fatal("profile still active")
	}
	dir := filepath.Join(root, "chrome-gmail")
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	lock := filepath.Join(dir, "SingletonLock")
	if err := os.WriteFile(lock, nil, 0600); err != nil {
		t.Fatal(err)
	}
	if removeMailProfiles(root) == nil {
		t.Fatal("cleared busy mailbox")
	}
	if err := os.Remove(lock); err != nil {
		t.Fatal(err)
	}
	if err := removeMailProfiles(root); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(dir); !os.IsNotExist(err) {
		t.Fatal("profile survived")
	}
}

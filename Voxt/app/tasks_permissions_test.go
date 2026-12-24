//go:build !windows

package main

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestTaskFilePermissions(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	home, err := filepath.EvalSymlinks(a.homeDir)
	if err != nil {
		t.Fatal(err)
	}
	a.homeDir = home
	path := filepath.Join(home, "report.txt")
	if err := os.WriteFile(path, []byte("before"), 0600); err != nil {
		t.Fatal(err)
	}
	request := func(item *taskItem, id, tool, file string, automatic bool) {
		t.Helper()
		args := `"content":"next"`
		if tool == "edit" {
			args = `"old_string":"before","new_string":"after"`
		}
		step := harness.Step{ID: id, Tool: tool, Input: `{"sandbox_permissions":"danger-full-access","file_path":"` + file + `",` + args + `}`}
		change(a, item, func(s *harness.Snapshot) {
			s.State = harness.Asking
			s.Asks = []harness.Ask{{ID: id, Step: step, Matched: true}}
		})
		did := item.run.(*fakeTask).did
		if slices.Contains(did, "allow "+id) != automatic {
			t.Fatalf("%s: actions %v, permission %+v", id, did, item.permissions)
		}
	}
	first := send(t, a, tt, "draft")
	request(first, "once", "write", path, false)
	a.replyTask(first.id, "once", true)
	request(first, "grant", "write", path, false)
	frames(tt)
	click(t, tt, "Allow for this turn")
	a.panelFold()
	request(first, "again", "write", path, true)
	if a.panel.open || !a.tasksSettingsModel().CanRevoke {
		t.Fatal("reuse opened the panel or hid revocation")
	}
	request(first, "other-tool", "edit", path, false)
	request(first, "other-file", "write", path+".txt", false)
	a.talkToTask("")
	second := send(t, a, tt, "another task")
	if first == second {
		t.Fatal("expected separate conversations")
	}
	request(second, "isolated", "write", path, false)
	a.revokeTaskPermissions()
	if a.tasksSettingsModel().CanRevoke {
		t.Fatal("revoked grants still active")
	}
	request(first, "revoked", "write", path, false)
	a.allowTaskFile(first.id, "revoked")
	answer(a, first, "done")
	a.talkToTask(first.id)
	send(t, a, tt, "follow up")
	request(first, "next-turn", "write", path, false)
	answer(a, first, "done")
	a.setTaskPermission(settings.TaskCritical)
	a.talkToTask(first.id)
	send(t, a, tt, "new document")
	request(first, "create", "write", path+".txt", true)
	request(first, "overwrite", "write", path, false)
	a.replyTask(first.id, "overwrite", false)
	if !slices.Contains(first.run.(*fakeTask).did, "refuse overwrite") {
		t.Fatal("missing denial")
	}
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	request(first, "retry", "write", path, false)
	answer(a, first, "done")
	a.setTaskPermission(settings.TaskAll)
	a.talkToTask(first.id)
	send(t, a, tt, "update")
	if err := os.WriteFile(path, []byte("again"), 0600); err != nil {
		t.Fatal(err)
	}
	request(first, "all", "edit", path, true)
	request(first, "hidden", "write", filepath.Join(home, ".secret.txt"), false)
	request(first, "shell", "bash", path, false)
	request(first, "outside", "write", filepath.Join(filepath.Dir(home), "outside.txt"), false)
	if err := os.Chmod(path, 0700); err != nil {
		t.Fatal(err)
	}
	request(first, "executable", "write", path, false)
}

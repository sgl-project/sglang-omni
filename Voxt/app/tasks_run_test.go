package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestTaskRunFile(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	item := send(t, a, tt, "create a program")
	const name = "hello $(ignore) world"
	dir := folderOf(t, a, map[string]string{name: "#!/bin/sh\nif test -f result.txt; then exit 7; fi\nprintf done > result.txt\n"})
	full := filepath.Join(dir, name)
	if err := os.Chmod(full, 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(full, filepath.Join(dir, "alias")); err != nil {
		t.Fatal(err)
	}
	answer(a, item, "Created.")
	tt = openListedTask(t, a, tt, item)
	target := item.executables[name]
	if target == nil || len(item.executables) != 1 {
		t.Fatalf("programs %v", item.executables)
	}
	result := filepath.Join(dir, "result.txt")
	click(t, tt, "Run file")
	click(t, tt, "Cancel")
	if _, err := os.Stat(result); !os.IsNotExist(err) {
		t.Fatal("ran before approval")
	}
	click(t, tt, "Run file")
	click(t, tt, "Run now")
	if data, err := os.ReadFile(result); err != nil || string(data) != "done" {
		t.Fatalf("run: %q %v %v", data, err, a.toasts)
	}
	a.runTaskFile(item.id, name, target)
	if len(a.toasts) == 0 || !strings.Contains(a.toasts[len(a.toasts)-1], "exit status 7") {
		t.Fatalf("missing failure: %v", a.toasts)
	}
	if err := os.Remove(full); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(full, []byte("#!/bin/sh\nprintf replaced > result.txt\n"), 0700); err != nil {
		t.Fatal(err)
	}
	a.runTaskFile(item.id, name, target)
	if data, err := os.ReadFile(result); err != nil || string(data) != "done" || len(a.toasts) == 0 || !strings.Contains(a.toasts[len(a.toasts)-1], "file changed") {
		t.Fatalf("replacement: %q %v %v", data, err, a.toasts)
	}
}

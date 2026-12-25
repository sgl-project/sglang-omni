package main

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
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
	if !strings.Contains(target.script, "printf done") || !has(tt, "printf done") {
		t.Fatal("no script preview")
	}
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

func TestTaskStopProgram(t *testing.T) {
	dir := t.TempDir()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	item := &taskItem{id: "local", cancelLaunch: cancel}
	a := &app{}
	a.tasks.items = []*taskItem{item}
	result := make(chan error, 1)
	go func() {
		result <- launchTaskExecutable(ctx, filepath.Join(dir, "test.sh"), "#!/bin/sh\ntouch ready\nsleep 30\n")
	}()
	for {
		if _, err := os.Stat(filepath.Join(dir, "ready")); err == nil {
			break
		}
		select {
		case err := <-result:
			t.Fatalf("script exited early: %v", err)
		case <-ctx.Done():
			t.Fatal("script did not start")
		case <-time.After(10 * time.Millisecond):
		}
	}
	a.stopTaskFile(item.id)
	select {
	case err := <-result:
		if err == nil || ctx.Err() != context.Canceled {
			t.Fatal("program was not stopped", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("stop did not end the program")
	}
}

func TestTaskBinaryHasNoRunAction(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	item := send(t, a, tt, "create a binary")
	folder := folderOf(t, a, map[string]string{"tool": "binary"})
	if err := os.Chmod(filepath.Join(folder, "tool"), 0700); err != nil {
		t.Fatal(err)
	}
	answer(a, item, "Created.")
	tt = openListedTask(t, a, tt, item)
	target := item.executables["tool"]
	if target == nil || target.script != "" || has(tt, "Run file") {
		t.Fatal("binary should only be revealed in Finder")
	}
	a.runTaskFile(item.id, "tool", target)
	if item.launching != nil || len(a.toasts) != 0 {
		t.Fatal("attempted to launch a binary")
	}
}

func TestTaskRejectUnreviewableScript(t *testing.T) {
	dir := t.TempDir()
	for _, data := range []string{"binary", "#!/bin/sh\n\x00", "#!/bin/sh\n" + strings.Repeat("x", 256<<10)} {
		full := filepath.Join(dir, "tool")
		if err := os.WriteFile(full, []byte(data), 0700); err != nil {
			t.Fatal(err)
		}
		if readTaskScript(full) != "" {
			t.Fatal("unreviewable program was runnable")
		}
	}
}

func TestTaskRunRequiresFullScript(t *testing.T) {
	const header = "#!/bin/sh\n"
	six := header + strings.Repeat("# comment\n", 5)
	exact := header + strings.Repeat("x", 400-len(header))
	for _, tc := range []struct {
		script  string
		allowed bool
	}{
		{six, true}, {exact, true}, {six + "echo hidden", false}, {exact + "y", false},
		{header + "echo \u202eabc", false}, {header + "echo a\u200bb", false}, {header + "echo a\rb", false},
		{header + "echo before\x1b[2Jafter", false},
	} {
		full := filepath.Join(t.TempDir(), "script")
		if err := os.WriteFile(full, []byte(tc.script), 0700); err != nil {
			t.Fatal(err)
		}
		got := readTaskScript(full)
		if tc.allowed && got != tc.script || !tc.allowed && got != "" {
			t.Fatalf("unexpected run eligibility for %q", tc.script)
		}
	}
}

func TestTaskProgramLifecycle(t *testing.T) {
	for _, action := range []string{"stop", "follow-up", "quit", "delete", "timeout"} {
		t.Run(action, func(t *testing.T) {
			a, tt, _ := newTasksApp(t)
			item := send(t, a, tt, "create a script")
			const name = "test.sh"
			dir := folderOf(t, a, map[string]string{name: "#!/bin/sh\nsleep 30\n"})
			if err := os.Chmod(filepath.Join(dir, name), 0700); err != nil {
				t.Fatal(err)
			}
			answer(a, item, "Created.")
			target := item.executables[name]
			if target == nil || target.script == "" {
				t.Fatal("missing script")
			}
			if action == "timeout" {
				old := taskProgramTimeout
				defer func() { taskProgramTimeout = old }()
				taskProgramTimeout = 20 * time.Millisecond
				a.runTaskFile(item.id, name, target)
				if item.launching != nil || len(a.toasts) == 0 || !strings.Contains(a.toasts[len(a.toasts)-1], "stopped after") {
					t.Fatal(a.toasts)
				}
				return
			}
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			item.launching, item.cancelLaunch, item.launchDone = target, cancel, make(chan struct{})
			close(item.launchDone)
			switch action {
			case "stop":
				panel := openListedTask(t, a, tt, item)
				click(t, panel, "Stop program")
			case "follow-up":
				a.sayToTask(item, "continue", "", false)
			case "quit":
				a.closeTasks()
			case "delete":
				a.forgetTask(item)
			}
			if ctx.Err() != context.Canceled {
				t.Fatal("did not stop script")
			}
		})
	}
}

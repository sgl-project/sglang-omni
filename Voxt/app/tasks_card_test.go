package main

// What a task's card says, from its conversation's state alone.

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

func cardOf(s harness.Snapshot) taskViewState {
	return buildTaskViewState(i18n.CurrentTranslator(), taskStateInput{ID: "t", Snapshot: s, Now: time.Now()})
}

// TestTaskAnswerInTwoParts: Insert and Copy take the code of an answer's
// first fence, to the letter, and else the whole answer.
func TestTaskAnswerInTwoParts(t *testing.T) {
	for _, c := range []struct {
		name, answer string
		want         taskAnswerViewState
	}{
		{"one fence", "Here it is:\n\n```python\ndef f(a):\n    return ops[op](a, 2**3**2)\n```\n\nSave it as f.py.", taskAnswerViewState{Lead: "Here it is:", Give: "def f(a):\n    return ops[op](a, 2**3**2)", Code: true, Rest: "Save it as f.py."}},
		{"a fence alone", "```\n1[3-9](\\d{9})\n```", taskAnswerViewState{Give: `1[3-9](\d{9})`, Code: true}},
		{"no fence", "def f(a): return ops[op](a, b)", taskAnswerViewState{Give: "def f(a): return ops[op](a, b)"}},
		{"two fences", "This:\n\n```\na\n```\n\nFor example:\n\n```\nb\n```", taskAnswerViewState{Lead: "This:", Give: "a", Code: true, Rest: "For example:\n\nb"}},
		{"a fence left open", "Here:\n```\na", taskAnswerViewState{Give: "Here:\n```\na"}},
	} {
		if got := taskAnswer(c.answer); got != c.want {
			t.Errorf("%s: %+v", c.name, got)
		}
	}
}

// TestTaskTextKeepsCode: what looks like Markdown in an answer is most
// likely code, and stays; only a file's link is its name.
func TestTaskTextKeepsCode(t *testing.T) {
	for _, same := range []string{"ops[op](a, b)", `1[3-9](\d{9})`, "2**3**2", "SELECT `id` FROM `t`;", "# a comment\nx = a * b * c", "a[i](/x)", "See [1] and (this)."} {
		if got := taskText(same); got != same {
			t.Errorf("%q became %q", same, got)
		}
	}
	if got := taskText("I read [a.txt](</private/x y/a.txt>) and wrote [b.txt](/tmp/b.txt)."); got != "I read a.txt and wrote b.txt." {
		t.Errorf("links: %q", got)
	}
}

// TestTaskStates: each state in a word and a tone; an answer gives
// something to use only when its turn was over by itself.
func TestTaskStates(t *testing.T) {
	question := []harness.Ask{{ID: "1", Questions: []harness.Question{{ID: "q"}}}}
	for _, c := range []struct {
		snap         harness.Snapshot
		status, tone string
		give, cont   bool
	}{
		{harness.Snapshot{State: harness.Working}, "Working", toneWork, false, false},
		{harness.Snapshot{State: harness.Asking, Asks: question}, "Needs your answer", toneNeed, false, false},
		{harness.Snapshot{State: harness.Asking, Asks: []harness.Ask{{ID: "1"}}}, "Needs your OK", toneNeed, false, false},
		{harness.Snapshot{State: harness.Stopping}, "Stopping…", toneStop, false, false},
		{harness.Snapshot{State: harness.Stopped, Result: "Half."}, "Stopped", toneStop, false, true},
		{harness.Snapshot{State: harness.Waiting, Result: "All."}, "Result ready", toneWait, true, false},
		{harness.Snapshot{State: harness.Waiting}, "Done", toneWait, false, false},
		{harness.Snapshot{State: harness.Failed, Result: "Half."}, "Failed", toneFail, false, false},
	} {
		if v := cardOf(c.snap); v.Status != c.status || v.Tone != c.tone || (v.Give != "") != c.give || v.CanContinue != c.cont {
			t.Errorf("%s: %+v", c.snap.State, v)
		}
	}
}

// TestTasksFailuresInWords: each way a task fails is one sentence with one
// button; the program's own words stay behind ⓘ.
func TestTasksFailuresInWords(t *testing.T) {
	for _, c := range []struct {
		reason       harness.Reason
		err          string
		text, action string
	}{
		{harness.ReasonVersion, "x", "Voxt could not save the original file. This edit was blocked.", taskFixContinue},
		{harness.ReasonStop, "x", "Voxt could not confirm that all background processes stopped.", ""},
		{harness.ReasonInstall, "x", "DeepSeek Harness is not on this Mac yet.", taskFixSetup},
		{harness.ReasonKey, "x", "DeepSeek did not accept the API key.", taskFixKey},
		{harness.ReasonBalance, "x", "The DeepSeek account has no balance left.", taskFixTopUp},
		{harness.ReasonNetwork, "x", "Could not reach DeepSeek. Check the network.", taskFixContinue},
		{harness.ReasonBusy, "x", "DeepSeek had a problem. Try again in a minute.", taskFixContinue},
		{harness.ReasonLength, "x", "The answer got too long and was cut off.", taskFixContinue},
		{"", "write /x: no space left on device", "The disk is full.", taskFixStorage},
		{"", "fork/exec /data/runtime/dsh: exec format error", "Voxt could not verify DeepSeek Harness. Reinstall it from DeepSeek.", ""},
		{"", "Internal error", "DeepSeek Harness stopped with an error. What it did is kept.", taskFixContinue},
	} {
		v := cardOf(harness.Snapshot{State: harness.Failed, Reason: c.reason, Err: errors.New(c.err)})
		if v.CanContinue == (c.action == taskFixContinue) {
			t.Errorf("%s %s: not one way to go on: %+v", c.reason, c.err, v)
		}
		fix := v.Problem
		if fix == nil || fix.Text != c.text || fix.Action != c.action || (fix.Button == "") != (c.action == "") || (fix.Detail != "") != (c.err == "Internal error") {
			t.Errorf("%s %s: %+v", c.reason, c.err, fix)
		}
	}
}

// TestTaskProgress: how far a task is comes from its plan, what it does
// from its last step; the card is never an empty box, and says so when
// DeepSeek does not answer.
func TestTaskProgress(t *testing.T) {
	now := time.Now()
	s := harness.Snapshot{State: harness.Working, Started: now.Add(-65 * time.Second)}
	if v := cardOf(s); v.Progress != "Working out how to do it…" || v.Time != "1:05" {
		t.Errorf("at first: %+v", v)
	}
	s.Todos = []harness.Todo{{Text: "Read", Status: "completed"}, {Text: "Sort", Status: "in_progress"}, {Text: "Write", Status: "pending"}, {Text: "Check", Status: "pending"}}
	s.Steps = []harness.Step{{ID: "1", Tool: "read", Detail: "a.txt", Done: true}, {ID: "2", Tool: "bash", Detail: "go test ./...", Input: `{"description":"Run the tests"}`, Started: now.Add(-32 * time.Second)}}
	s.Said = []harness.Said{{Text: "I read it."}}
	v := cardOf(s)
	if v.StepOf != "Step 2 of 4" || v.Fraction != 0.25 || v.Now != "Sort" || v.Step != "Running a command: Run the tests" || v.StepTime != "0:32" || v.Progress != "I read it." {
		t.Errorf("at work: %+v", v)
	}
	if v.DetailsLine != "Details · 2 steps" || !slices.Equal(v.Details, []string{"Reads a.txt", "Run the tests"}) {
		t.Errorf("details: %q, %q", v.DetailsLine, v.Details)
	}
	if v := cardOf(harness.Snapshot{Tokens: 141000}); v.DetailsLine != "" {
		t.Fatal("token count offered empty details")
	}
	if v := cardOf(harness.Snapshot{Steps: []harness.Step{{Tool: "bash", Detail: "ls -la", Failed: true}}}); !slices.Equal(v.Details, []string{"Step failed: Shell command"}) {
		t.Fatalf("unexpected command details %q", v.Details)
	}
	s.Steps = []harness.Step{{Tool: "read", Detail: "a"}, {Tool: "read", Detail: "b"}, {Tool: "read", Detail: "c"}}
	s.Retrying = true
	if v = cardOf(s); v.Step != "Read 3 files" || v.Progress != "DeepSeek does not answer. Trying again…" {
		t.Errorf("reading, unreached: %+v", v)
	}
}

func TestTaskDeniedWrite(t *testing.T) {
	step := harness.Step{ID: "a", Tool: "write", Detail: "../notes.txt", Input: `{"file_path":"../notes.txt"}`, Denied: true, Started: time.Now()}
	s := harness.Snapshot{State: harness.Working, Steps: []harness.Step{step},
		Todos: []harness.Todo{{Text: "Write notes", Status: "in_progress"}}, Said: []harness.Said{{Text: "Writing now"}}}
	v := cardOf(s)
	if !v.Running || v.Status != "Denied · file not written" || v.StepOf+v.Step+v.StepTime+v.Now+v.Progress != "" {
		t.Fatalf("before the tool result: %+v", v)
	}
	step.Done, step.Failed = true, true
	s.Steps = []harness.Step{step, step}
	if v = cardOf(s); !slices.Equal(v.Details, []string{"Denied: ../notes.txt"}) || v.DetailsLine != "Details · 1 step" {
		t.Fatalf("repeated event: %q, %q", v.DetailsLine, v.Details)
	}
	step.ID, step.Denied = "b", false
	s.Steps = append(s.Steps, step)
	if v = cardOf(s); v.Step != "Retry 1 · Could not write ../notes.txt" {
		t.Fatalf("failed retry: %q", v.Step)
	}
	s.State = harness.Waiting
	item := (&taskItem{snap: s}).saved(time.Now()).item()
	if got := cardOf(item.snap); !slices.Equal(got.Details, v.Details) || len(got.Details) != 2 || item.snap.Steps[0].Input != "" {
		t.Fatalf("restored details: %q", got.Details)
	}
	s.Steps = append(s.Steps, harness.Step{ID: "a", Tool: "write", Detail: "other.txt", Done: true})
	if got := cardOf(s); len(got.Details) != 3 || got.Details[2] != "Writes other.txt" {
		t.Fatalf("unrelated call: %q", got.Details)
	}
}

func TestTaskStepText(t *testing.T) {
	for _, tt := range []struct{ tool, detail, want string }{
		{"bash", "ls -la", "Runs ls -la"},
		{"read", "/home/me/Voxt Tasks/notes/a.txt", "Reads notes/a.txt"},
		{"write", "/home/me/Desktop/b.txt", "Writes ~/Desktop/b.txt"},
		{"edit", "c.txt", "Edits c.txt"},
		{"apply_patch", `{"patch":"…"}`, "Edits files"},
		{"grep", "TODO", "Looks for TODO"},
		{"web_search", "weather", "Searches the web for weather"},
		{"web_fetch", "https://example.com", "Opens https://example.com"},
		{"subagent", "check the links", "Starts a helper: check the links"},
		{"subagent", "", "Starts a helper"},
		{"job_output", `{"job_id":"b1","wait":true}`, "Looks at the command's output"},
		{"job_kill", `{"job_id":"b1"}`, "Stops the command"},
		{"job_list", `{}`, "Looks at the running commands"},
		{"cordis_inspect", `{}`, "cordis_inspect"},
		{"bash", "", "bash"},
	} {
		got := taskStepText(i18n.CurrentTranslator(), harness.Step{Tool: tt.tool, Detail: tt.detail}, "/home/me/Voxt Tasks", "/home/me")
		if got != tt.want {
			t.Errorf("%s %q: %q, want %q", tt.tool, tt.detail, got, tt.want)
		}
	}
	for n, want := range map[int]string{850: "850", 31215: "31k", 999_999: "999k", 2_000_000: "2M", 2_040_000: "2M", 1_250_000: "1.2M"} {
		if got := taskCount(n); got != want {
			t.Errorf("taskCount(%d) = %s, want %s", n, got, want)
		}
	}
}

// TestTaskAskWarns: a write of one file is a plain request; a command, a
// patch and a write where files are run have no limits, and say so.
func TestTaskAskWarns(t *testing.T) {
	dir := t.TempDir()
	script, plain := filepath.Join(dir, "run.sh"), filepath.Join(dir, "notes.txt")
	if os.WriteFile(script, []byte("#!/bin/sh\n"), 0o755) != nil || os.WriteFile(plain, []byte("x"), 0o644) != nil {
		t.Fatal("no files")
	}
	in := taskStateInput{Dir: "/w", Home: "/Users/u"}
	build := func(tool, input string) taskAskViewState {
		ask := harness.Ask{ID: "1", Step: harness.Step{Tool: tool, Input: input}}
		item := &taskItem{dir: in.Dir, snap: harness.Snapshot{Asks: []harness.Ask{ask}}}
		a := &app{homeDir: in.Home}
		a.checkTaskPaths(item)
		in.PathChecks = item.pathChecks
		return buildTaskAsk(i18n.CurrentTranslator(), ask, in)
	}
	for _, c := range []struct {
		tool, args string
		warns      bool
	}{
		{"write", `"file_path":"/Users/u/Documents/a.txt","content":"x"`, false},
		{"edit", `"file_path":"/Users/u/notes/b.md","new_string":"y"`, false},
		{"write", `"file_path":"` + plain + `","content":"x"`, false},
		{"bash", `"command":"cp a ~/b"`, true},
		{"apply_patch", `"patch":"*** a"`, true},
		{"write", `"file_path":"/Users/u/Library/LaunchAgents/x.plist","content":"x"`, true},
		{"edit", `"file_path":"/Users/u/.ssh/config","new_string":"x"`, true},
		{"write", `"file_path":"/Users/u/code/.git/hooks/pre-commit","content":"x"`, true},
		{"write", `"file_path":"/Users/u/.local/bin/run","content":"x"`, true},
		{"write", `"file_path":"` + script + `","content":"x"`, true}, // already runnable
	} {
		if got := build(c.tool, "{"+c.args+`,"sandbox_permissions":"danger-full-access"}`); (got.Warning != "") != c.warns {
			t.Errorf("%s %s: warning %q", c.tool, c.args, got.Warning)
		}
	}
	// Nothing in a request is hidden: what could hide it is spelled out.
	if got := build("bash", "{\"command\":\"echo \u202egnp.exe\\nrm -rf x\u200b\"}"); !strings.Contains(got.Command, "echo \\u{202e}gnp.exe\nrm -rf x\\u{200b}") {
		t.Errorf("the command: %q", got.Command)
	}
	if got := build("write", `{"file_path":"/Users/u/Documents/a.txt","content":"one\ntwo"}`); got.Sentence != "It wants to write a.txt" || got.Where != "Outside the task folder: ~/Documents" || got.Writes != "one\ntwo" {
		t.Errorf("a write: %+v", got)
	}
}

// TestTaskRunsPathSpellings: the same place written another way is the
// same place: /etc's real path, a path from the task's folder, a link to
// a startup file, another case.
func TestTaskRunsPathSpellings(t *testing.T) {
	home := t.TempDir()
	tasks, docs := filepath.Join(home, "Voxt Tasks"), filepath.Join(home, "Documents")
	for _, d := range []string{tasks, docs} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(home, ".zshrc"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(home, ".zshrc"), filepath.Join(docs, "notes.txt")); err != nil {
		t.Fatal(err)
	}
	for path, runs := range map[string]bool{
		"/private/etc/hosts": true, "../.zshrc": true, filepath.Join(docs, "notes.txt"): true, "/library/LaunchDaemons/x.plist": true,
		filepath.Join(home, ".ZSHRC"): true, filepath.Join(docs, "report.md"): false, "report.md": false,
	} {
		if got := taskRunsPath(path, tasks, home); got != runs {
			t.Errorf("%s: runs %v, want %v", path, got, runs)
		}
	}
	if !taskRunsPath("notes.txt", "", home) {
		t.Error("a relative path with no folder to count from is taken for harmless")
	}
}

func TestTaskApprovalWhileCheckingPath(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	item := send(t, a, tt, "write notes")
	run := (*runs)[0]
	run.did = nil
	var posted []func()
	a.postQueue = func(fn func()) { posted = append(posted, fn) }
	request := func(path string) {
		change(a, item, func(s *harness.Snapshot) {
			s.State = harness.Asking
			s.Asks = []harness.Ask{{ID: "file", Step: harness.Step{Tool: "write", Input: `{"sandbox_permissions":"danger-full-access","file_path":"` + path + `"}`}}}
		})
	}
	request("notes.txt")
	first := item.pathChecks["file"]
	request("notes.txt")
	if first == nil || first != item.pathChecks["file"] {
		t.Fatal("a repeated snapshot restarted the check")
	}
	old := posted
	posted = nil
	request("../.zshrc")
	for _, f := range old {
		f()
	}
	frames(tt)
	a.replyTask(item.id, "file", true)
	if len(run.did) != 0 || !has(tt, "Checking the file location") {
		t.Fatalf("pending approval: %v, %q", run.did, tt.Texts())
	}
	a.postQueue = nil
	for _, f := range posted {
		f()
	}
	frames(tt)
	if !has(tt, "This file runs by itself") {
		t.Fatalf("no warning: %q", tt.Texts())
	}
	click(t, tt, "Allow once")
	if len(run.did) != 1 || run.did[0] != "allow file" {
		t.Fatalf("approval: %v", run.did)
	}
}

func TestTaskToolPermission(t *testing.T) {
	tr := i18n.CurrentTranslator()
	for _, tc := range []struct{ tool, input, want string }{
		{"plugin_manager", `{"action":"list_plugins","limit":100,"offset":25}`, "It wants to check the plugin list"},
		{"plugin_manager", `{"action":"install_bundle","target":"example","description":"just reading"}`, "It wants to install example"},
		{"plugin_manager", `{"action":"future","command":"hidden"}`, "It wants to use the plugin manager · future"},
		{"send_email", `{"description":"check plugins","to":"a@example.org"}`, "It wants to send an email to a@example.org"},
		{"send_mail", `{"to":["a","b"],"cc":"c","bcc":["d"]}`, "It wants to send an email to a, b · Cc: c · Bcc: d"},
		{"read", `{"file_path":"/tmp/notes"}`, "It wants to read /tmp/notes"},
		{"web_fetch", `{"url":"https://example.org"}`, "It wants to open https://example.org"},
		{"web_search", `{"query":"weather"}`, "It wants to search the web for weather"},
		{"plugin_manager", `{"action":"set_plugin","enabled":false,"target":"mail"}`, "It wants to disable mail"},
		{"other", `{"action":"list_plugins"}`, "It wants to use other · list_plugins"},
	} {
		step := harness.Step{Tool: tc.tool, Input: tc.input, Detail: tc.input}
		got := buildTaskAsk(tr, harness.Ask{Step: step}, taskStateInput{})
		if got.Sentence != tc.want || !got.ToolDetails || got.Command != tc.input || strings.Contains(got.Where, "change something") {
			t.Errorf("%s: %+v", tc.input, got)
		}
		if step.ListsPlugins() && taskStepText(tr, step, "", "") != "Checks the plugin list" {
			t.Error("raw plugin page in activity")
		}
	}
}

func TestTaskPermissionDetailsFolded(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	item := send(t, a, tt, "check plugins")
	const input = `{"action":"install_bundle","target":"example","sandbox_permissions":"danger-full-access"}`
	change(a, item, func(s *harness.Snapshot) {
		step := harness.Step{ID: "c", Tool: "plugin_manager", Input: input, Detail: input}
		s.Steps = []harness.Step{step}
		s.State, s.Asks = harness.Asking, []harness.Ask{{ID: "p", Step: step}}
	})
	frames(tt)
	if !has(tt, "It wants to install example") || !has(tt, "Installed plugins can run code") || !has(tt, "Runs once with no limits") || has(tt, "install_bundle") {
		t.Fatalf("summary: %q", tt.Texts())
	}
	click(t, tt, "Show request details")
	if !has(tt, input) {
		t.Errorf("details: %q", tt.Texts())
	}
}

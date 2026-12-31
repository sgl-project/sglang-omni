package main

// What a task's card says, from its conversation's state alone.

import (
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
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
	if got := taskText(`I read [a.txt](<C:\Users\u\x y\a.txt>) and wrote [b.txt](C:/w/b.txt).`); got != "I read a.txt and wrote b.txt." {
		t.Errorf("Windows paths: %q", got)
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
		{harness.Snapshot{State: harness.Waiting}, "No final reply", toneWait, false, false},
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
		{harness.ReasonPath, "x", "Voxt blocked this change because the file path was unclear. Ask the task to use the full path without . or .. components.", ""},
		{harness.ReasonVersion, "x", "Voxt could not save the original file. This edit was blocked.", taskFixContinue},
		{harness.ReasonStop, "x", "Voxt could not confirm that all background processes stopped.", ""},
		{harness.ReasonInstall, "x", i18n.Platform("DeepSeek Harness is not on this Mac yet.", "DeepSeek Harness is not on this PC yet."), taskFixSetup},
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
		{"write", "/home/me/Desktop/b.txt", "Writes " + filepath.FromSlash("~/Desktop/b.txt")}, // the system's separators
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
	script, plain := filepath.Join(dir, map[bool]string{false: "run.sh", true: "run.ps1"}[runtime.GOOS == "windows"]), filepath.Join(dir, "notes.txt")
	if os.WriteFile(script, []byte("#!/bin/sh\n"), 0o755) != nil || os.WriteFile(plain, []byte("x"), 0o644) != nil {
		t.Fatal("no files")
	}
	// A Windows path has its drive; slashes keep it plain in JSON.
	drive := map[bool]string{true: "C:"}[runtime.GOOS == "windows"]
	in := taskStateInput{Dir: filepath.FromSlash(drive + "/w"), Home: filepath.FromSlash(drive + "/Users/u")}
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
		{"write", `"file_path":"` + drive + `/Users/u/Documents/a.txt","content":"x"`, false},
		{"edit", `"file_path":"` + drive + `/Users/u/notes/b.md","new_string":"y"`, false},
		{"write", `"file_path":"` + filepath.ToSlash(plain) + `","content":"x"`, false},
		{"bash", `"command":"cp a ~/b"`, true},
		{"apply_patch", `"patch":"*** a"`, true},
		{"write", `"file_path":"` + drive + `/Users/u/Library/LaunchAgents/x.plist","content":"x"`, true},
		{"edit", `"file_path":"` + drive + `/Users/u/.ssh/config","new_string":"x"`, true},
		{"write", `"file_path":"` + drive + `/Users/u/code/.git/hooks/pre-commit","content":"x"`, true},
		{"write", `"file_path":"` + drive + `/Users/u/go/bin/check","content":"x"`, true},
		{"write", `"file_path":"` + drive + `/Users/u/.local/bin/run","content":"x"`, true},
		{"write", `"file_path":"` + filepath.ToSlash(script) + `","content":"x"`, true}, // already runnable
	} {
		if got := build(c.tool, "{"+c.args+`,"sandbox_permissions":"danger-full-access"}`); (got.Warning != "") != c.warns {
			t.Errorf("%s %s: warning %q", c.tool, c.args, got.Warning)
		}
	}
	// Nothing in a request is hidden: what could hide it is spelled out.
	if got := build("bash", "{\"command\":\"echo \u202egnp.exe\\nrm -rf x\u200b\"}"); !strings.Contains(got.Command, "echo \\u{202e}gnp.exe\nrm -rf x\\u{200b}") {
		t.Errorf("the command: %q", got.Command)
	}
	if got := build("write", `{"file_path":"`+drive+`/Users/u/Documents/a.txt","content":"one\ntwo"}`); got.Sentence != "It wants to write a.txt" || got.Where != "Outside the task folder: "+filepath.FromSlash("~/Documents") || len(got.Preview) != 1 || got.Preview[0].Text != "one\ntwo" {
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
	cases := map[string]bool{
		"../.zshrc": true, filepath.Join(home, ".ZSHRC"): true, filepath.Join(docs, "report.md"): false, "report.md": false,
	}
	if runtime.GOOS == "windows" {
		cases[filepath.Join(os.Getenv("SystemRoot"), "System32", "drivers", "etc", "hosts")] = true
		cases[filepath.Join(home, "AppData", "Roaming", "Microsoft", "Windows", "Start Menu", "Programs", "Startup", "x.lnk")] = true
		cases[filepath.Join(home, "Documents", "PowerShell", "Microsoft.PowerShell_profile.ps1")] = true
	} else {
		cases["/private/etc/hosts"], cases["/library/LaunchDaemons/x.plist"] = true, true
	}
	// A link elsewhere to ~/.zshrc is ~/.zshrc: Windows makes one only
	// with the symbolic link privilege.
	if err := os.Symlink(filepath.Join(home, ".zshrc"), filepath.Join(docs, "notes.txt")); err == nil {
		cases[filepath.Join(docs, "notes.txt")] = true
	} else if runtime.GOOS != "windows" {
		t.Fatal(err)
	}
	for path, runs := range cases {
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
	if a.tasksAsking() != 0 || len(run.did) != 0 || !has(tt, "Checking the file location") {
		t.Fatalf("pending approval: %v, %q", run.did, tt.Texts())
	}
	front := a.front
	a.front = panelNotes
	if !listensOnCard(t, a, item) {
		t.Fatal("a file check kept the recording off the task card")
	}
	a.front = front
	a.postQueue = nil
	for _, f := range posted {
		f()
	}
	frames(tt)
	if a.tasksAsking() != 1 || !has(tt, "This file may run automatically") {
		t.Fatalf("no warning: %q", tt.Texts())
	}
	click(t, tt, "Allow once")
	if a.tasksAsking() != 0 || len(run.did) != 1 || run.did[0] != "allow file" {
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
	a, tt, runs := newTasksApp(t)
	item := send(t, a, tt, "check plugins")
	const input = `{"action":"install_bundle","target":"example","sandbox_permissions":"danger-full-access"}`
	change(a, item, func(s *harness.Snapshot) {
		step := harness.Step{ID: "c", Tool: "plugin_manager", Input: input, Detail: input}
		s.Steps = []harness.Step{step}
		s.State, s.Asks = harness.Asking, []harness.Ask{{ID: "p", Step: step}, {ID: "next", Step: harness.Step{Tool: "bash", Input: `{"command":"pwd"}`}}}
	})
	frames(tt)
	if !has(tt, "Pending requests: 2") || has(tt, "Voxt cannot confirm what this command") || !has(tt, "It wants to install example") || !has(tt, "Installed plugins can run code") || !has(tt, "Runs once with no limits") || has(tt, "install_bundle") {
		t.Fatalf("summary: %q", tt.Texts())
	}
	click(t, tt, "Show request details")
	if !has(tt, input) {
		t.Errorf("details: %q", tt.Texts())
	}
	click(t, tt, "Install plugin")
	if !slices.Equal((*runs)[0].did, []string{"allow p"}) {
		t.Fatalf("unexpected decision: %v", (*runs)[0].did)
	}
	change(a, item, func(s *harness.Snapshot) { s.Asks = s.Asks[1:] })
	frames(tt)
	if !has(tt, "pwd") || has(tt, "Pending requests:") || has(tt, "install_bundle") {
		t.Fatalf("next request: %q", tt.Texts())
	}
}

func TestTaskPermissionChinese(t *testing.T) {
	translator := i18n.NewTranslator("zh-Hans")
	for _, tc := range []struct{ tool, input, title, impact string }{
		{"bash", `{"command":"rm 草稿.txt","description":"只查看"}`, "文件不会进入废纸篓", "任务说明：只查看"},
		{"bash", `{"command":"mv a.txt b.txt"}`, "可能覆盖已有文件", ""},
		{"bash", `{"command":"cat a && rm b","description":"查看文件"}`, "具体影响无法确认", "任务说明："},
		{"bash", `{"command":"ls a\\nrm b"}`, "具体影响无法确认", ""},
		{"bash", `{"command":"rm -rf data"}`, "删除 data 和里面的全部内容", ""},
		{"bash", `{"command":"cat $(pwd)"}`, "具体影响无法确认", ""},
		{"write", `{"file_path":"/tmp/a","content":""}`, "要写入 a", "原有内容会被清空"},
		{"grep", `{"pattern":"合同","path":"/tmp/docs"}`, "在文件内容中搜索 合同", "搜索范围：/tmp/docs"},
		{"send_email", `{"to":"a@example.org","subject":"日程"}`, "它想发邮件给 a@example.org", "邮件主题：日程"},
	} {
		v := buildTaskAsk(translator, harness.Ask{Step: harness.Step{Tool: tc.tool, Input: tc.input}}, taskStateInput{})
		if tc.tool == "send_email" && v.Confirm != "允许" {
			t.Errorf("email confirmation: %q", v.Confirm)
		}
		if !strings.Contains(v.Sentence, tc.title) || !strings.Contains(v.Impact, tc.impact) || v.Command == "" {
			t.Errorf("%s: %+v", tc.input, v)
		}
	}
	if v := buildTaskAsk(translator, harness.Ask{Step: harness.Step{Tool: "voxt_browser"}, Mail: &harness.MailReview{To: "a@example.org"}}, taskStateInput{}); v.Sentence != "要发送这封邮件吗？" || v.Mail == nil || v.Mail.To != "a@example.org" {
		t.Errorf("browser mail approval: %+v", v)
	}
}

func TestTaskPermissionPreview(t *testing.T) {
	tr := i18n.NewTranslator("zh-Hans")
	build := func(tool, input string) taskAskViewState {
		return buildTaskAsk(tr, harness.Ask{Step: harness.Step{Tool: tool, Input: input}}, taskStateInput{})
	}
	edit := build("edit", `{"file_path":"/tmp/notes","old_string":"周一","new_string":"周二","replace_all":true}`)
	if !strings.Contains(edit.Impact, "所有匹配") || len(edit.Preview) != 2 || edit.Preview[0].Text != "周一" || edit.Preview[1].Text != "周二" {
		t.Fatalf("edit: %+v", edit)
	}
	removed := build("edit", `{"file_path":"/tmp/a","old_string":"旧地址","new_string":""}`)
	missing := build("edit", `{"file_path":"/tmp/a","old_string":"旧地址"}`)
	if !strings.Contains(removed.Impact, "删除") || strings.Contains(missing.Impact, "删除") || len(missing.Preview) != 2 || !strings.Contains(missing.Preview[1].Text, "无法预览") {
		t.Fatalf("removed: %+v missing: %+v", removed, missing)
	}
	long := strings.Repeat("甲", 155)
	mail := build("send_mail", `{"to":["`+long+`","middle@example.org","`+long+`"],"cc":[],"bcc":"hidden@example.org","body":"`+long+`"}`)
	if !strings.Contains(mail.Sentence, "middle@example.org") || !strings.Contains(mail.Sentence, "密送：hidden@example.org") || strings.Contains(mail.Where, "无法确认") || len(mail.Preview) != 1 || mail.Preview[0].Text != long || mail.Preview[0].Short != strings.Repeat("甲", 150)+"…" {
		t.Fatalf("mail: %+v", mail)
	}
	unknown := build("send_email", `{"to":"a","bcc":[{"name":"b"}]}`)
	if !strings.Contains(unknown.Where, "无法确认") || !strings.Contains(unknown.Preview[0].Text, "无法预览") {
		t.Fatalf("unknown: %+v", unknown)
	}
}

func TestTaskPermissionExpandPreview(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	item := send(t, a, tt, "check edit")
	(*runs)[0].did = nil
	change(a, item, func(s *harness.Snapshot) {
		s.State, s.Asks = harness.Asking, []harness.Ask{{ID: "edit", Step: harness.Step{Tool: "edit", Input: `{"file_path":"/tmp/notes","old_string":"Monday","new_string":"Tuesday\na\nb\nc\nlast line"}`}}}
	})
	frames(tt)
	if !has(tt, "Monday") || !has(tt, "Tuesday") || has(tt, "last line") || has(tt, "old_string") {
		t.Fatalf("preview: %q", tt.Texts())
	}
	click(t, tt, "Show full text")
	if !has(tt, "last line") || has(tt, "old_string") || len((*runs)[0].did) != 0 {
		t.Fatalf("expanded: %q, decisions: %v", tt.Texts(), (*runs)[0].did)
	}
}

func TestTaskPluginApprovalScope(t *testing.T) {
	tr := i18n.NewTranslator("zh-Hans")
	for _, tc := range []struct{ input, label, scope string }{
		{`{"action":"list_bundles","limit":25}`, "", "不会安装插件"},
		{`{"action":"install_bundle","target":"demo"}`, "安装插件", "以后的任务"},
		{`{"action":"install_bundle","target":"demo","approvedBuilds":["build-one","build-two"]}`, "信任脚本并安装", "build-one, build-two"},
		{`{"action":"set_version_exemption","target":"demo@1","runtimeVersion":"0.3.0-rc.2","enabled":true,"acceptRisk":true}`, "允许跳过检查", "数据丢失"},
		{`{"action":"set_plugin","target":"demo","enabled":false}`, "停用插件", "其他任务"},
	} {
		step := harness.Step{Tool: "plugin_manager", Input: tc.input}
		v := buildTaskAsk(tr, harness.Ask{Step: step}, taskStateInput{})
		if step.ListsPlugins() || v.Confirm != tc.label || !strings.Contains(v.Where+v.Impact+v.Warning, tc.scope) || v.Command != tc.input {
			t.Errorf("%s: %+v", tc.input, v)
		}
	}
}

func TestTaskPanelPersistentApproval(t *testing.T) {
	r := newPanelRig(t)
	item := r.begin("find a plugin")
	run := (*r.runs)[0]
	run.did = nil
	r.change(item, func(s *harness.Snapshot) {
		s.State, s.Asks = harness.Asking, []harness.Ask{{ID: "setup", Step: harness.Step{Tool: "plugin_manager", Input: `{"action":"install_bundle","target":"demo","approvedBuilds":["builder"]}`}}}
	})
	r.a.panelTaskKey()
	frames(r.tt)
	if !r.a.panel.keyed || !r.has("Trust scripts and install") || !r.has("builder") || !r.has("future tasks") || r.has("Allow once") {
		t.Fatalf("scope: %q", r.tt.Texts())
	}
	r.key(ui.Cmd, ui.KeyEnter)
	if len(run.did) != 0 {
		t.Fatalf("shortcut granted persistent access: %v", run.did)
	}
	r.key(0, ui.KeyEscape)
	if !slices.Equal(run.did, []string{"refuse setup"}) {
		t.Fatalf("escape: %v", run.did)
	}
}

func TestTaskComputerSetting(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	if a.tasksSettingsModel().Computer || !a.tasksPageModel(time.Now()).PermissionHint {
		t.Fatal("computer tool must be opt-in")
	}
	tt.SetSize(windowWidth, 1700)
	click(t, tt, "Vocode settings")
	if err := tt.ClickControl(i18n.Platform("Control Mac apps and browsers", "Control Windows apps and browsers")); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if runtime.GOOS == "windows" {
		// Windows asks for no permission to control apps, and has no
		// Chrome of the user's for tasks.
		if has(tt, "Request permissions in order") || has(tt, "Open Accessibility") || has(tt, "Use my Chrome (for developers)") || !has(tt, "Isolated Chrome opens") {
			t.Fatalf("Windows settings: %v", tt.Texts())
		}
		return
	}
	if !has(tt, "Request permissions in order") || !has(tt, "Open Accessibility") || !has(tt, "Open Screen Recording") {
		t.Fatalf("missing system settings: %v", tt.Texts())
	}
	for _, account := range []string{"", "chrome", ""} {
		a.setTaskAccount(account == "chrome")
		frames(tt)
		if has(tt, "Not connected. Install") != (account == "chrome") || has(tt, "Isolated Chrome opens") == (account == "chrome") {
			t.Fatalf("account %q: %v", account, tt.Texts())
		}
	}
	a.computerSetup = taskComputerSetup{Checked: true, Access: true, Screen: true}
	frames(tt)
	if !has(tt, "Allowed") || !has(tt, "Check again") || has(tt, "Request permissions in order") || has(tt, "Open Accessibility") || has(tt, "Open Screen Recording") {
		t.Fatal(tt.Texts())
	}
	a.computerSetup = taskComputerSetup{Failed: true}
	frames(tt)
	if !has(tt, "Unable to check") || has(tt, "Not allowed") {
		t.Fatal(tt.Texts())
	}
	a.computerSetup = taskComputerSetup{Checked: true, Screen: true}
	if !a.tasksPageModel(time.Now()).PermissionHint {
		t.Fatal("missing Accessibility needs a hint")
	}
	a.computerSetup = taskComputerSetup{Checked: true, Access: true}
	if a.tasksPageModel(time.Now()).PermissionHint {
		t.Fatal("optional screen recording must not keep the hint active")
	}
	a.navigate(tasksPath)
	frames(tt)
	item := send(t, a, tt, "read a test control")
	if !a.tasksSettingsModel().Computer || !(*runs)[0].cfg.Computer || !(*runs)[0].cfg.Approve {
		t.Fatal("setting was not propagated independently")
	}
	a.setTaskComputer(false)
	if !a.tasksSettingsModel().Computer {
		t.Fatal("interrupted a running session")
	}
	answer(a, item, "Done")
	a.setTaskComputer(false)
	a.talkToTask(item.id)
	send(t, a, tt, "continue normally")
	if len(*runs) != 2 || (*runs)[1].cfg.Computer || (*runs)[1].cfg.ID != "s1" || !slices.Contains((*runs)[0].did, "close") {
		t.Fatal("old session retained computer access")
	}
}

func TestComputerApprovalScope(t *testing.T) {
	tr := i18n.NewTranslator("zh-Hans")
	ask := harness.Ask{ComputerConsent: "voxt-action", Step: harness.Step{Tool: "voxt_computer", Input: `{"app":"com.apple.Safari","action":"fill","value":"周一","element":"e7","description":"填写日期"}`}}
	v := buildTaskAsk(tr, ask, taskStateInput{})
	if !strings.Contains(v.Sentence, "Safari") || v.Confirm != "允许" || len(v.Preview) != 1 || v.Preview[0].Text != "周一" {
		t.Fatalf("%+v", v)
	}
	ask.ComputerConsent = "Allow computer use to launch if needed, read, capture, and control Safari?\n\nDetails"
	v = buildTaskAsk(tr, ask, taskStateInput{})
	if !strings.Contains(v.Impact, "Safari") || v.Confirm != "本次会话允许" || !strings.Contains(v.Command, "Details") {
		t.Fatalf("%+v", v)
	}
}

func TestTaskBrowserApproval(t *testing.T) {
	tr := i18n.NewTranslator("zh-Hans")
	for _, tt := range []struct{ input, want string }{
		{`{"action":"open","url":"https://example.org/"}`, "后台 Chrome 浏览器"},
		{`{"action":"read","url":"https://example.org/"}`, "发给任务模型"},
		{`{"action":"fill","url":"https://example.org/","label":"标题","value":"周会"}`, "填写网页上的“标题”"},
		{`{"action":"click","url":"https://example.org/","label":"发送"}`, "点击网页上的“发送”"},
	} {
		v := buildTaskAsk(tr, harness.Ask{Step: harness.Step{Tool: "voxt_browser", Input: tt.input}}, taskStateInput{})
		if v.Where != "https://example.org/" || !strings.Contains(v.Sentence, tt.want) || v.Confirm != "允许" || v.Command != tt.input {
			t.Fatalf("%+v", v)
		}
		if strings.Contains(tt.input, "fill") && (len(v.Preview) != 1 || v.Preview[0].Text != "周会") {
			t.Fatal("missing fill preview")
		}
		if strings.Contains(tt.input, "click") && !strings.Contains(v.Warning, "提交") {
			t.Fatal("missing submit warning")
		}
	}
}

func TestTaskComputerSetupSkipsGranted(t *testing.T) {
	for _, tt := range []struct {
		s    taskComputerSetup
		want string
	}{
		{taskComputerSetup{}, ""},
		{taskComputerSetup{Checking: true}, ""},
		{taskComputerSetup{Checked: true}, privacyAccessibility},
		{taskComputerSetup{Checked: true, Screen: true}, privacyAccessibility},
		{taskComputerSetup{Checked: true, Access: true}, privacyScreenCapture},
		{taskComputerSetup{Checked: true, Access: true, Screen: true}, ""},
	} {
		if got := tt.s.nextPane(); got != tt.want {
			t.Errorf("%+v got %q want %q", tt.s, got, tt.want)
		}
	}
}

func TestTaskPermissionSequence(t *testing.T) {
	for _, tc := range []struct {
		access, screen bool
		prev, want     string
	}{
		{false, false, "", privacyAccessibility}, {true, false, "", privacyScreenCapture},
		{false, false, privacyAccessibility, ""}, {true, false, privacyAccessibility, privacyScreenCapture},
		{true, true, privacyAccessibility, ""}, {true, false, privacyScreenCapture, ""}, {false, true, privacyScreenCapture, ""},
	} {
		if got := (taskComputerSetup{Checked: true, Access: tc.access, Screen: tc.screen}).nextAfter(tc.prev); got != tc.want {
			t.Fatal(tc, got)
		}
	}
}

func TestTaskTurnUsage(t *testing.T) {
	item := taskItem{snap: harness.Snapshot{ID: "main", State: harness.Stopped, Reason: harness.ReasonRepeated, Tokens: 1300000, TurnTokens: 26000, TurnAgentTokens: 8000}}
	saved := item.saved(time.Now()).item()
	v := cardOf(saved.snap)
	if !strings.Contains(v.DetailsLine, "26k tokens this turn") || !slices.Equal(v.Details, []string{"This turn: 26000 tokens", "Included from subagents: 8000 tokens", "Conversation total: 1300000 tokens"}) || v.Note == "" || !v.CanContinue {
		t.Fatalf("%+v", v)
	}
	item.snap.Reason = harness.ReasonBudget
	v = cardOf(item.saved(time.Now()).item().snap)
	if !v.CanContinue || !strings.Contains(v.Note, "25 replies") {
		t.Fatalf("budget stop: %+v", v)
	}
}

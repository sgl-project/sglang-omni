package main

// The Tasks page with fake conversations: what the user says and sees
// from the draft to the next words. What a card shows is in
// tasks_card_test.go, the panel in tasks_panel_test.go.

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// fakeTask is a conversation that the test moves on (change): what is
// said to it goes where harness.Session puts it.
type fakeTask struct {
	mu      sync.Mutex
	cfg     harness.Config
	snap    harness.Snapshot
	changes chan struct{}
	said    []fakeWords
	sayErr  error

	services         []harness.Service
	stopErr, listErr error
	// did is what else was done to it: "stop", "close", "allow 1",
	// "refuse 1", "skip 1".
	did     []string
	answers []map[string]string
}

type fakeWords struct{ words, context string }

func (f *fakeTask) do(what string) { f.mu.Lock(); f.did = append(f.did, what); f.mu.Unlock() }
func (f *fakeTask) Start()         { f.do("start") }
func (f *fakeTask) Stop()          { f.do("stop") }
func (f *fakeTask) Close()         { f.do("close") }
func (f *fakeTask) InUse() bool    { return len(f.services) != 0 }
func (f *fakeTask) Services() ([]harness.Service, error) {
	return slices.Clone(f.services), f.listErr
}
func (f *fakeTask) StopService(service harness.Service) error {
	f.do("stop service " + itoa(service.PID))
	if f.stopErr != nil {
		return f.stopErr
	}
	i := slices.Index(f.services, service)
	if i < 0 {
		return errors.New("unknown service")
	}
	f.services = slices.Delete(f.services, i, i+1)
	return nil
}
func (f *fakeTask) SayWithBackup(words, context, backupDir string) error {
	f.mu.Lock()
	f.cfg.BackupDir = backupDir
	defer f.mu.Unlock()
	if f.sayErr != nil {
		return f.sayErr
	}
	f.said = append(f.said, fakeWords{words, context})
	if f.snap.State.Busy() {
		f.snap.Words = append(slices.Clone(f.snap.Words), words)
	} else {
		f.snap = harness.Snapshot{ID: f.snap.ID, State: harness.Working, Words: []string{words}, Started: time.Now()}
	}
	return nil
}
func (f *fakeTask) Allow(ask string, yes bool) error {
	f.do(map[bool]string{true: "allow ", false: "refuse "}[yes] + ask)
	return nil
}
func (f *fakeTask) Answer(ask string, answers map[string]string) error {
	if answers == nil {
		f.do("skip " + ask)
		return nil
	}
	f.answers = append(f.answers, answers)
	return nil
}
func (f *fakeTask) Changes() <-chan struct{} { return f.changes }
func (f *fakeTask) Snapshot() harness.Snapshot {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.snap
}

// fakeTasks makes a's tasks run on fakes, with a runtime and a key.
func fakeTasks(t *testing.T, a *app) *[]*fakeTask {
	t.Helper()
	a.homeDir = t.TempDir()
	a.findHarness = func() (string, error) { return "/dsh", nil }
	a.keys = &memKeys{m: map[string]string{"llm.deepseek": "sk-test"}}
	a.setTasksOn(true)
	a.updateSettings(func(s *settings.Settings) { s.Features.TaskTold = true })
	var runs []*fakeTask
	a.newTaskRun = func(cfg harness.Config) taskRun {
		id := cfg.ID
		if id == "" {
			id = "s" + itoa(len(runs)+1)
		}
		runs = append(runs, &fakeTask{cfg: cfg, changes: make(chan struct{}), snap: harness.Snapshot{ID: id, State: harness.Waiting}})
		return runs[len(runs)-1]
	}
	return &runs
}

// newTasksApp is the app on the Tasks page, with fake tasks.
func newTasksApp(t *testing.T) (*app, *ui.Tester, *[]*fakeTask) {
	t.Helper()
	a, _, tt := newTestApp(t)
	runs := fakeTasks(t, a)
	tt.SetSize(windowWidth, 1400)
	a.navigate(tasksPath)
	frames(tt)
	return a, tt, runs
}

// send sends text as the draft and returns the task it went to.
func send(t *testing.T, a *app, tt *ui.Tester, text string) *taskItem {
	t.Helper()
	a.tasksUI.draft = text
	frames(tt)
	click(t, tt, "Send")
	frames(tt)
	if len(a.tasks.items) == 0 {
		t.Fatalf("nothing sent: %+v", a.tasks.problem)
	}
	return a.tasks.items[0]
}

// change moves item's conversation on.
func change(a *app, item *taskItem, edit func(*harness.Snapshot)) {
	run := item.run.(*fakeTask)
	run.mu.Lock()
	edit(&run.snap)
	run.mu.Unlock()
	a.taskChanged(item, run.Snapshot())
}

// answer ends item's turn with result.
func answer(a *app, item *taskItem, result string) {
	change(a, item, func(s *harness.Snapshot) {
		s.State, s.Result, s.Ended, s.Asks = harness.Waiting, result, time.Now(), nil
	})
}

// flatTasks are the tasks of the page in order.
func flatTasks(view tasksViewState) []taskViewState {
	all := slices.Clone(view.Tasks)
	for _, day := range view.Days {
		all = append(all, day.Tasks...)
	}
	return all
}

// TestTasksPageSendsWhatTheUserChecked: spoken words wait for a look;
// Send gives them to a new conversation, word for word, in the tasks'
// own folder, with the key of Models and nothing asked on the way.
func TestTasksPageSendsWhatTheUserChecked(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	a.sessionEnded(session.Snapshot{ID: "s1", State: session.Done, Task: true, Result: "make Notos.TXT"})
	a.sessionEnded(session.Snapshot{ID: "s2", State: session.Done, Task: true, Result: "then list it"})
	if want := "make Notos.TXT\nthen list it"; a.tasksUI.draft != want || len(*runs) != 0 {
		t.Fatalf("draft %q, %d sent", a.tasksUI.draft, len(*runs))
	}
	send(t, a, tt, " make notes.txt \n")
	own, home := filepath.Join(a.homeDir, "Voxt Tasks"), filepath.Join(a.dataDir(), "harness", "home")
	if len(*runs) != 1 || !slices.Equal((*runs)[0].said, []fakeWords{{"make notes.txt", ""}}) {
		t.Fatalf("sent %+v", *runs)
	}
	if cfg := (*runs)[0].cfg; cfg.Dir != own || cfg.Home != home || !cfg.Approve || !cfg.Bare || !slices.Equal(cfg.Command, []string{"/dsh"}) || !slices.Equal(cfg.Env, []string{"DEEPSEEK_API_KEY=sk-test"}) {
		t.Errorf("ran as %+v", cfg)
	}
	if st, err := os.Stat(own); err != nil || !st.IsDir() {
		t.Errorf("the tasks' folder: %v", err)
	}
	if a.tasksUI.draft != "" || !has(tt, "Working · 0:0") {
		t.Errorf("after: draft %q, %q", a.tasksUI.draft, tt.Texts())
	}
}

// The row opens the same conversation for live and later follow-ups.
func TestTasksPageIsOneConversation(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	item := send(t, a, tt, "write a poem")
	tt = openListedTask(t, a, tt, item)
	a.talkToTask(item.id)
	a.tasks.selection.Text = "the selected words"
	send(t, a, tt, "about the sea")
	run := (*runs)[0]
	if len(*runs) != 1 || len(run.said) != 2 || run.said[1].words != "about the sea" || !strings.Contains(run.said[1].context, "the selected words") {
		t.Fatalf("%d conversations, said %+v", len(*runs), run.said)
	}
	if a.tasks.to != "" || a.tasks.selection.Text != "" || !hasExact(tt, "about the sea") {
		t.Errorf("after: to %q, selection %q, %q", a.tasks.to, a.tasks.selection.Text, tt.Texts())
	}
	answer(a, item, "Waves come and go.")
	if !has(tt, "Result ready") || !hasExact(tt, "Waves come and go.") {
		t.Fatalf("the turn is over: %q", tt.Texts())
	}
	a.talkToTask(item.id)
	send(t, a, tt, "shorter")
	if len(*runs) != 1 || run.said[2] != (fakeWords{"shorter", ""}) {
		t.Fatalf("%d conversations, said %+v", len(*runs), run.said)
	}
	answer(a, item, "Waves.")
	for _, text := range []string{"write a poem", "about the sea", "Waves come and go.", "shorter", "Waves."} {
		if !hasExact(tt, text) {
			t.Errorf("no %q in %q", text, tt.Texts())
		}
	}
	// The same draft can be made a task of its own.
	a.talkToTask(item.id)
	a.tasksUI.draft = "something else"
	frames(tt)
	click(t, tt, "Make it a new task")
	send(t, a, tt, "something else")
	if len(*runs) != 2 || len(a.tasks.items) != 2 {
		t.Errorf("%d conversations, %d tasks", len(*runs), len(a.tasks.items))
	}
}

// Stopping from the list and resuming keep the same session.
func TestTasksPageStops(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	item := send(t, a, tt, "number the files")
	run := (*runs)[0]
	change(a, item, func(s *harness.Snapshot) { s.Steps = []harness.Step{{ID: "1", Tool: "bash", Detail: "ls"}} })
	click(t, tt, "Stop")
	if !slices.Contains(run.did, "stop") {
		t.Fatalf("not stopped: %q", run.did)
	}
	change(a, item, func(s *harness.Snapshot) { s.State = harness.Stopping })
	if !has(tt, "Stopping…") || hasExact(tt, "Stop") {
		t.Errorf("while it stops: %q", tt.Texts())
	}
	change(a, item, func(s *harness.Snapshot) {
		s.State, s.Ended, s.StoppedProcesses = harness.Stopped, time.Now(), true
		s.Todos = []harness.Todo{{Text: "Read files", Status: "completed"}, {Text: "Number files", Status: "in_progress"}}
	})
	panel := openListedTask(t, a, tt, item)
	if !has(panel, "Stopped") || !hasExact(panel, "Background processes started this turn also stopped.") ||
		hasExact(panel, "Copy") || !has(panel, "Send") {
		t.Errorf("stopped: %q", panel.Texts())
	}
	a.panelFold()
	click(t, tt, "Resume task")
	if len(*runs) != 1 || run.said[1] != (fakeWords{"Go on from where you stopped.", ""}) {
		t.Errorf("went on with %+v", run.said)
	}
	frames(tt)
	panel = openListedTask(t, a, tt, item)
	if has(panel, run.said[1].words) || has(panel, "Plan progress") {
		t.Fatal("generated instructions were shown as conversation")
	}
}

// TestTasksPageTriesAgain: a task that failed gets a new process on its
// own session, with the key of now; one that failed before it did
// anything is asked the same again, with what went along.
func TestTasksPageTriesAgain(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	a.tasks.selection.Text = "milk, eggs"
	item := send(t, a, tt, "sort this")
	fail := func() {
		change(a, item, func(s *harness.Snapshot) {
			s.State, s.Reason, s.Err, s.Ended = harness.Failed, harness.ReasonNetwork, errors.New("x"), time.Now()
		})
	}
	fail()
	if !has(tt, "Could not reach DeepSeek. Check the network.") {
		t.Fatalf("the card: %q", tt.Texts())
	}
	_ = a.keys.Set("llm.deepseek", "", "sk-new")
	a.taskSpoken("sort this differently", "other list", panelNotes, "test-field", "")
	click(t, tt, "Try again")
	if a.tasksUI.draft != "sort this differently" || a.tasks.selection.Text != "other list" || a.tasks.target != panelNotes {
		t.Errorf("retry changed another draft: %q, %q, %+v", a.tasksUI.draft, a.tasks.selection.Text, a.tasks.target)
	}
	if len(*runs) != 2 || (*runs)[1].cfg.ID != "s1" || (*runs)[1].said[0] != (*runs)[0].said[0] || !slices.Contains((*runs)[0].did, "close") {
		t.Fatalf("%d conversations, %q", len(*runs), tt.Texts())
	}
	if len(item.turns) != 0 {
		t.Errorf("the words show twice: %+v", item.turns)
	}
	if !slices.Equal((*runs)[1].cfg.Env, []string{"DEEPSEEK_API_KEY=sk-new"}) {
		t.Error("not with the key of now")
	}
	change(a, item, func(s *harness.Snapshot) { s.Said = []harness.Said{{Text: "Sorting."}} })
	fail()
	click(t, tt, "Try again")
	if last := (*runs)[len(*runs)-1]; last.said[0] != (fakeWords{"Go on from where you stopped.", ""}) {
		t.Errorf("a task that had begun: %+v", last.said)
	}
}

func TestTasksPageBackup(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	if a.prefs.Features.TaskBackup {
		t.Fatal("backups enabled without asking")
	}
	click(t, tt, "Task settings")
	if err := tt.ClickControl("Back up the task folder"); err != nil {
		t.Fatal(err)
	}
	a.settingsOpen = false
	frames(tt)
	send(t, a, tt, "edit a file")
	if got := (*runs)[0].cfg.BackupDir; got != filepath.Join(a.harnessDir(), "Backups") {
		t.Fatalf("backup folder %q", got)
	}
}

// TestTasksPageAsksFirst: the page header leads to Settings → Tasks, the
// one place of its switch. When enabled, the next task asks and its
// request is shown whole and answered once.
func TestTasksPageAsksFirst(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	click(t, tt, "Task settings")
	if a.shownPath() != tasksSettingsPath || !a.prefs.Features.TaskAsk || !has(tt, "~/Voxt Tasks") {
		t.Fatalf("Task settings shows %s, %q", a.shownPath(), tt.Texts())
	}
	if err := tt.ClickControl("Ask before changing other files"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if a.prefs.Features.TaskAsk {
		t.Fatal("could not turn off approval")
	}
	if err := tt.ClickControl("Ask before changing other files"); err != nil {
		t.Fatal(err)
	}
	a.settingsOpen = false
	frames(tt)
	if !a.prefs.Features.TaskAsk || !hasExact(tt, "Task folder: ~/Voxt Tasks") {
		t.Fatalf("the switch: %+v, %q", a.prefs.Features, tt.Texts())
	}
	item := send(t, a, tt, "write a file")
	if !(*runs)[0].cfg.Approve {
		t.Fatal("the task does not ask")
	}
	command := "printf a > /tmp/a && " + strings.Repeat("echo long; ", 40) + "rm -rf ~/Documents"
	change(a, item, func(s *harness.Snapshot) {
		s.State, s.Asks = harness.Asking, []harness.Ask{{ID: "1", Step: harness.Step{ID: "c1", Tool: "bash", Detail: "printf a",
			Input: `{"command":"` + command + `","sandbox_permissions":"danger-full-access"}`}}}
	})
	if a.navBadge(tasksPath) != "1" || !has(tt, "Needs your OK") {
		t.Errorf("badge %q, %q", a.navBadge(tasksPath), tt.Texts())
	}
	if !has(tt, "entire command") || !has(tt, command) || has(tt, "danger-full-access") || !has(tt, "Runs once with no limits") {
		t.Errorf("the request is not shown whole, or in JSON: %q", tt.Texts())
	}
	click(t, tt, "Don't allow")
	click(t, tt, "Allow once")
	if got := (*runs)[0].did; !slices.Equal(got, []string{"refuse 1", "allow 1"}) {
		t.Errorf("replies %q", got)
	}
}

// TestTasksPageQuestions: one question is answered by the option clicked;
// several wait for Send, with the user's own words in place of an option;
// Don't answer leaves them open.
func TestTasksPageQuestions(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	item := send(t, a, tt, "plan a trip")
	run := (*runs)[0]
	where := harness.Question{ID: "where", Text: "Where to?", Options: []harness.Option{{Label: "Kyoto"}, {Label: "Osaka", Detail: "By train"}}}
	when := harness.Question{ID: "when", Text: "When?", Options: []harness.Option{{Label: "May"}}}
	ask := func(id string, questions ...harness.Question) {
		change(a, item, func(s *harness.Snapshot) {
			s.State, s.Asks = harness.Asking, []harness.Ask{{ID: id, Questions: questions}}
		})
	}
	ask("1", where)
	if !has(tt, "Needs your answer") || !hasExact(tt, "By train") {
		t.Errorf("the question: %q", tt.Texts())
	}
	click(t, tt, "Osaka")
	ask("2", where, when)
	click(t, tt, "Kyoto")
	if len(run.answers) != 1 || !has(tt, "1 of 2 answered") {
		t.Fatalf("answers %+v, %q", run.answers, tt.Texts())
	}
	*a.tasksUI.typedFor(item.id + "/2/when") = " next spring "
	frames(tt)
	if err := tt.ClickControl("Send the answers"); err != nil {
		t.Fatal(err)
	}
	if len(run.answers) != 2 || run.answers[0]["where"] != "Osaka" || run.answers[1]["where"] != "Kyoto" || run.answers[1]["when"] != "next spring" {
		t.Errorf("answers %+v", run.answers)
	}
	ask("3", when)
	click(t, tt, "Don't answer")
	if !slices.Contains(run.did, "skip 3") {
		t.Errorf("did %q", run.did)
	}
}

// TestTasksReportOfFilesIsNotInserted: an answer that only says what its
// turn did to files is not for the app the user writes in, so to go on
// comes first, with a command in it too; an answer of words or of code is,
// in the same task too.
func TestTasksReportOfFilesIsNotInserted(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	dir := folderOf(t, a, nil)
	a.taskSpoken("make todo.txt", "", proto.App{Name: "Notes", PID: 7}, "test-field", "")
	item := send(t, a, tt, a.tasksUI.draft)
	tt = openListedTask(t, a, tt, item)
	for _, c := range []struct {
		name, result string
		steps        []harness.Step
		file         string
		insert       bool
	}{
		{"a file made by a command", "I made todo.txt.", nil, "one", false},
		{"words alone", "Three things.", nil, "", true},
		{"the same file again", "I changed todo.txt.", nil, "one, two", false},
		{"a file outside the folder", "It is on the desktop.", []harness.Step{{Tool: "write", Done: true}}, "", false},
		{"a write that failed", "I may not write there.", []harness.Step{{Tool: "write", Failed: true}}, "", true},
		{"a file and a command", "It is served. To stop it:\n```\nkill 2257\n```", nil, "three", false},
		{"code alone", "Here:\n```\nls\n```", nil, "", true},
	} {
		if item.snap.State == harness.Waiting {
			a.talkToTask(item.id)
			send(t, a, tt, c.name)
		}
		if c.file != "" {
			if err := os.WriteFile(filepath.Join(dir, "todo.txt"), []byte(c.file), 0o600); err != nil {
				t.Fatal(err)
			}
		}
		change(a, item, func(s *harness.Snapshot) { s.Steps = c.steps })
		answer(a, item, c.result)
		frames(tt)
		if hasExact(tt, "Insert") != c.insert || !hasExact(tt, "Copy") || !hasExact(tt, "Send") {
			t.Errorf("%s: %q", c.name, tt.Texts())
		}
	}
}

// Restarting restores conversations, including older ones, but never marks
// unfinished work as complete. Turning off history clears saved tasks.
func TestTasksAreKept(t *testing.T) {
	dir := testDir(t)
	a, _, tt := newTestAppIn(t, dir)
	fakeTasks(t, a)
	a.navigate(tasksPath)
	send(t, a, tt, "at work")
	removed := send(t, a, tt, "removed")
	answer(a, removed, "x")
	item := send(t, a, tt, "first")
	answer(a, item, "One.")
	a.talkToTask(item.id)
	send(t, a, tt, "second")
	change(a, item, func(s *harness.Snapshot) {
		s.Steps = []harness.Step{{ID: "c1", Tool: "bash", Detail: "ls", Input: `{"command":"ls"}`, Done: true}}
	})
	item.run.(*fakeTask).services = []harness.Service{{Name: "node", PID: 4101}}
	answer(a, item, "Two.")
	saveTestVersion(t, a, item)
	a.removeTask(removed.id)
	folder := item.dir
	a.quit()

	b, _, tt2 := newTestAppIn(t, dir)
	if len(b.tasks.items) != 2 {
		t.Fatalf("kept %d tasks", len(b.tasks.items))
	}
	kept, stopped := b.tasks.items[0], b.tasks.items[1]
	if !kept.snap.HasVersions || stopped.snap.HasVersions {
		t.Error("saved versions did not match the restored sessions")
	}
	if kept.services != nil {
		t.Error("a saved conversation retained service handles")
	}
	if kept.title() != "first" || len(kept.turns) != 1 || kept.turns[0].Result != "One." || kept.snap.Result != "Two." || kept.snap.State != harness.Waiting || len(kept.snap.Steps) != 1 || kept.snap.Steps[0].Input != "" {
		t.Errorf("the conversation: %+v, %+v", kept.turns, kept.snap)
	}
	if view := buildTaskViewState(i18n.CurrentTranslator(), b.taskInput(stopped, time.Now())); view.Tone != toneStop || view.Note == "" || !view.CanContinue {
		t.Errorf("the task at work at the quit: %+v", view)
	}
	runs := fakeTasks(t, b)
	tt2.SetSize(windowWidth, windowMinHeight)
	b.navigate(tasksPath)
	b.talkToTask(kept.id)
	send(t, b, tt2, "third")
	if len(*runs) != 1 || (*runs)[0].cfg.ID != "s3" || (*runs)[0].cfg.Dir != folder || (*runs)[0].said[0].words != "third" || len(kept.turns) != 2 {
		t.Errorf("went on with %+v", *runs)
	}
	b.updateSettings(func(s *settings.Settings) { s.Privacy.KeepHistory = false })
	b.quit()
	c, _, _ := newTestAppIn(t, dir)
	if len(c.tasks.items) != 0 {
		t.Errorf("with Keep history off, %d tasks were kept", len(c.tasks.items))
	}

	old := savedTask{ID: "o", Session: "s9", Prompt: "old", Added: []string{"more"}, State: "done", Message: "Done."}.item()
	if old.title() != "old" || !slices.Equal(old.snap.Words, []string{"old", "more"}) || old.snap.State != harness.Waiting || old.snap.ID != "s9" || old.snap.Result != "Done." {
		t.Errorf("a task of an earlier version: %+v", old.snap)
	}
}

// TestTasksAtWorkAreKept: a task at work is in the document before its
// turn is over, so that its conversation is there if Voxt breaks off.
func TestTasksAtWorkAreKept(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	item := send(t, a, tt, "first")
	answer(a, item, "One.")
	a.talkToTask(item.id)
	send(t, a, tt, "second")
	var kept []savedTask
	data, _, err := a.lib.store.Documents().Get(t.Context(), tasksKey)
	if err != nil || json.Unmarshal(data, &kept) != nil || len(kept) != 1 {
		t.Fatalf("kept %s, %v", data, err)
	}
	if s := kept[0]; s.Session != "s1" || len(s.Turns) != 1 || s.Words[0] != "second" || s.State != harness.Working {
		t.Errorf("kept %+v", s)
	}
}

// TestTasksAskMeFirstReachesATaskAtRest: the setting holds for the next
// words of a conversation that is there, which goes on.
func TestTasksAskMeFirstReachesATaskAtRest(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	a.setTaskAsk(false)
	item := send(t, a, tt, "first")
	if (*runs)[0].cfg.Approve || (*runs)[0].cfg.Bare {
		t.Fatal("explicit opt-out lost")
	}
	a.setTaskAsk(true)
	a.talkToTask(item.id)
	send(t, a, tt, "also this")
	if len(*runs) != 1 {
		t.Fatal("a turn at work was broken off")
	}
	answer(a, item, "One.")
	for _, words := range []string{"second", "third"} {
		a.talkToTask(item.id)
		send(t, a, tt, words)
		answer(a, item, "Yes.")
	}
	if len(*runs) != 2 || !(*runs)[1].cfg.Approve || (*runs)[1].cfg.ID != "s1" || !slices.Contains((*runs)[0].did, "close") {
		t.Errorf("went on with %d: %+v", len(*runs), (*runs)[len(*runs)-1].cfg)
	}
}

// TestTasksRemoveWaitsForTheWordsOnTheirWay: a task is not taken off
// while words may be on their way to it.
func TestTasksRemoveWaitsForTheWordsOnTheirWay(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	item := send(t, a, tt, "first")
	answer(a, item, "One.")
	var late []func()
	a.postQueue = func(fn func()) { late = append(late, fn) }
	a.talkToTask(item.id)
	a.tasksUI.draft = "second"
	a.sendTask()
	a.removeTask(item.id)
	for _, fn := range late {
		fn()
	}
	if len((*runs)[0].said) != 2 || a.task(item.id) == nil {
		t.Errorf("said %+v", (*runs)[0].said)
	}
}

// TestTasksAtRestSleep: only the tasks spoken to last keep their process,
// and one that left something running; the others' next words start one
// again, which the Session does.
func TestTasksAtRestSleep(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	for i := range tasksAwake + 2 {
		item := send(t, a, tt, "task "+itoa(i))
		if i == 1 {
			(*runs)[i].services = []harness.Service{{Name: "node", PID: 4101}}
		}
		answer(a, item, "Yes.")
	}
	for i, run := range *runs {
		if closed := slices.Contains(run.did, "close"); closed != (i == 0) {
			t.Errorf("task %d: closed %v", i, closed)
		}
	}
}

// TestTasksNeedTheKeyOfModels: without a key nothing is sent and the page leads to the key's setup.
func TestTasksNeedTheKeyOfModels(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	_ = a.keys.Set("llm.deepseek", "", "")
	a.tasksUI.draft = "look"
	a.sendTask()
	frames(tt)
	if len(*runs) != 0 || a.tasksUI.draft != "look" || !has(tt, "Choose task model") {
		t.Fatalf("without a key: %d sent, draft %q, %q", len(*runs), a.tasksUI.draft, tt.Texts())
	}
	click(t, tt, "Choose task model")
	click(t, tt, "DeepSeek · Add API key…")
	if a.shownPath() != tasksPath || !a.provDlg.open || a.provDlg.id != "deepseek" {
		t.Errorf("Add the key: on %s, dialog %+v", a.shownPath(), a.provDlg.providerDialogLocalUI)
	}
}

// TestTasksFolder: a folder that holds the home folder would let tasks
// change everything in it without asking.
func TestTasksFolder(t *testing.T) {
	a, _, _ := newTasksApp(t)
	old := chooseFolder
	t.Cleanup(func() { chooseFolder = old })
	for dir, ok := range map[string]bool{
		a.homeDir: false, filepath.Dir(a.homeDir): false, "/": false, a.homeDir + "/": false,
		filepath.Join(a.homeDir, "code"): true, a.homeDir + "-other": true,
	} {
		a.updateSettings(func(s *settings.Settings) { s.Features.TaskDir = "" })
		chooseFolder = func(_ *app, _, _ string, then func(string)) { then(dir) }
		a.chooseTasksFolder()
		if got := a.prefs.Features.TaskDir; (got == dir) != ok {
			t.Errorf("%s: the folder is %q", dir, got)
		}
	}
}

// TestAnswerToTask: what the user asked of Rewrite becomes a task's text,
// with the selected text, in the panel, and nothing is sent.
func TestAnswerToTask(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	a.navigate("/home")
	target := proto.App{PID: 4242, Name: "Notes"}
	card := answerCard{open: true, id: "s1", kind: store.KindRewrite, text: "I cannot make files.", target: target,
		input: session.TextInput{Raw: " put these into a table file ", Selection: "milk, eggs"}}
	offered := func(c answerCard) bool {
		a.answer = c
		return buildSessionCardViewState(i18n.CurrentTranslator(), a.sessionCardProjectionInput()).CanTask
	}
	translated, typed := card, card
	translated.kind, typed.input.Raw = store.KindTranslate, ""
	if offered(translated) || offered(typed) || !offered(card) {
		t.Fatal("the card offers a task of a translation or of nothing, or not of a request")
	}
	a.answerToTask()
	frames(tt)
	if a.answer.open || a.shownPath() == tasksPath || !a.panel.draft || a.tasksUI.draft != "put these into a table file" || a.tasks.selection.Text != "milk, eggs" || a.tasks.target != target || len(*runs) != 0 {
		t.Fatalf("card open %v, on %s, panel %+v, draft %q", a.answer.open, a.shownPath(), a.panel, a.tasksUI.draft)
	}
	a.findHarness = func() (string, error) { return "", harness.ErrNotInstalled }
	a.tasksShown()
	if offered(card) {
		t.Error("without DeepSeek Harness the card offers a task")
	}
}

// TestTasksDisclosures: a click on the details of a card, and on the
// command of a request, shows what is under it.
func TestTasksDisclosures(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	item := send(t, a, tt, "tidy up")
	change(a, item, func(s *harness.Snapshot) {
		s.Steps = []harness.Step{{ID: "1", Tool: "read", Detail: "a.md", Done: true}}
	})
	tt = openListedTask(t, a, tt, item)
	click(t, tt, flatTasks(a.tasksPageModel(time.Now()))[0].DetailsLine)
	if !has(tt, "a.md") {
		t.Errorf("the details: %q", tt.Texts())
	}
	change(a, item, func(s *harness.Snapshot) {
		s.State, s.Asks = harness.Asking, []harness.Ask{{ID: "1", Step: harness.Step{ID: "c1", Tool: "bash", Input: `{"command":"mkdir notes"}`}}}
	})
	frames(tt)
	click(t, tt, "Show the command")
	if !has(tt, "mkdir notes") {
		t.Errorf("the command: %q", tt.Texts())
	}
}

// TestAnswerToTaskNeedsHarness: who never set DeepSeek Harness up, nor
// opened the Tasks page, is not offered it on a Rewrite card.
func TestAnswerToTaskNeedsHarness(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.answer = answerCard{open: true, id: "s1", kind: store.KindRewrite, text: "Done.", input: session.TextInput{Raw: "make it short"}}
	offered := func() bool {
		return buildSessionCardViewState(i18n.CurrentTranslator(), a.sessionCardProjectionInput()).CanTask
	}
	if offered() {
		t.Error("offered without DeepSeek Harness")
	}
	a.findHarness = func() (string, error) { return "/dsh", nil }
	a.setTasksOn(true)
	if !offered() {
		t.Error("not offered with it")
	}
	a.setTasksOn(false)
	if offered() {
		t.Error("offered after Tasks was turned off")
	}
}

// Tasks at work stay on top. Rows open in the panel. Search includes earlier turns.
func TestTasksPageDays(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	now := time.Now()
	for i := range tasksBatch + 5 {
		item := &taskItem{id: "t" + itoa(i), snap: harness.Snapshot{Words: []string{"old task " + itoa(i)}, State: harness.Waiting, Started: now, Ended: now, Result: "answer " + itoa(i)}}
		if i == 22 {
			item.turns = []taskTurn{{Words: []string{"tidy the notes", "and the Photos too"}, Result: "The REPORT is written."}}
		}
		a.tasks.items = append(a.tasks.items, item)
	}
	running := harness.Snapshot{Words: []string{"still at work"}, State: harness.Working, Started: now}
	a.tasks.items = append(a.tasks.items, &taskItem{id: "run", run: &fakeTask{snap: running}, snap: running})
	view := a.tasksPageModel(now)
	if len(flatTasks(view)) != tasksBatch+1 || view.More != "Show 5 older tasks" || view.Tasks[0].Title != "still at work" || view.Days[0].Title != "Today" {
		t.Fatalf("%d tasks, more %q", len(flatTasks(view)), view.More)
	}
	if row := view.Days[0].Tasks[0]; row.Open || row.Line != "answer 0" {
		t.Errorf("a row: %+v", row)
	}
	frames(tt)
	click(t, tt, "old task 0")
	if !a.panel.open || a.panel.current != "t0" || a.tasksPageModel(now).Days[0].Tasks[0].Open {
		t.Error("a click does not open the row")
	}
	a.panelFold()
	for query, want := range map[string][]string{
		"NOTES": {"tidy the notes"}, "photos": {"tidy the notes"}, "report is": {"tidy the notes"},
		"old task 2": {"old task 2", "old task 20", "old task 21", "tidy the notes", "old task 23", "old task 24"}, "zebra": nil,
	} {
		a.tasksUI.query = query
		view = a.tasksPageModel(now)
		var got []string
		for _, task := range flatTasks(view)[1:] {
			got = append(got, task.Title)
		}
		if !slices.Equal(got, want) || (view.NoMatch != "") != (query == "zebra") {
			t.Errorf("%q: %q, no match %q", query, got, view.NoMatch)
		}
	}
}

// TestTasksChangesReachTheWindowAFewTimesASecond: changes that come
// within taskPostEvery reach the window once, the newest; a new state
// goes at once.
func TestTasksChangesReachTheWindowAFewTimesASecond(t *testing.T) {
	a, _, _ := newTasksApp(t)
	run := &fakeTask{changes: make(chan struct{}), snap: harness.Snapshot{State: harness.Working, Words: []string{"x"}, Started: time.Now()}}
	item := &taskItem{id: "b", run: run, gone: make(chan struct{})}
	posted := make(chan harness.Snapshot, 10)
	a.postQueue = func(fn func()) { fn(); posted <- item.snap }
	waits, release := make(chan time.Duration, 1), make(chan time.Time)
	old := taskAfter
	taskAfter = func(d time.Duration) <-chan time.Time { waits <- d; return release }
	t.Cleanup(func() { taskAfter = old })
	edit := func(f func(*harness.Snapshot)) { run.mu.Lock(); f(&run.snap); run.mu.Unlock() }
	step := func(s *harness.Snapshot) { s.Steps = append(slices.Clone(s.Steps), harness.Step{}) }
	watched := make(chan struct{})
	go func() { a.watchTask(item, run, item.gone); close(watched) }()
	edit(step)
	run.changes <- struct{}{}
	if s := <-posted; len(s.Steps) != 1 {
		t.Fatalf("first: %d steps", len(s.Steps))
	}
	edit(step)
	run.changes <- struct{}{} // within the wait: held
	if d := <-waits; d <= 0 || d > taskPostEvery {
		t.Errorf("wait %v", d)
	}
	for range 38 {
		edit(step)
	}
	select {
	case s := <-posted:
		t.Fatalf("posted during the wait: %d steps", len(s.Steps))
	default:
	}
	release <- time.Now()
	if s := <-posted; len(s.Steps) != 40 {
		t.Errorf("after the wait: %d steps, not the newest", len(s.Steps))
	}
	edit(func(s *harness.Snapshot) { s.State, s.Asks = harness.Asking, []harness.Ask{{ID: "q"}} })
	run.changes <- struct{}{}
	if s := <-posted; s.State != harness.Asking {
		t.Errorf("the request: %s", s.State)
	}
	close(item.gone)
	<-watched
}

func TestTasksHistoryScrollsUnderToolbar(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	const height = 500
	tt.SetSize(windowWidth, height)
	now := time.Now().AddDate(0, 0, -1)
	for i := range tasksBatch + 5 {
		a.tasks.items = append(a.tasks.items, &taskItem{id: "t" + itoa(i), snap: harness.Snapshot{
			Words: []string{"history " + itoa(i)}, State: harness.Waiting, Started: now, Ended: now,
		}})
	}
	frames(tt)
	start, ok := tt.Find("Task settings")
	if !ok {
		t.Fatal("missing toolbar")
	}
	scroll := func(dy float32) {
		tt.Scroll(windowWidth*3/4, height-60, 0, dy)
		frames(tt)
		if r, ok := tt.Find("Task settings"); !ok || r != start {
			t.Fatalf("toolbar moved: %v to %v", start, r)
		}
	}
	visible := func(label string) {
		t.Helper()
		if r, ok := tt.Find(label); !ok || r.Y < start.Y+start.H || r.Y+r.H > height {
			t.Fatalf("%s not visible: %v", label, r)
		}
	}
	scroll(3000)
	visible("Show 5 older tasks")
	click(t, tt, "Show 5 older tasks")
	frames(tt)
	scroll(3000)
	visible("history 24")
	scroll(-3000)
	visible("history 0")
}

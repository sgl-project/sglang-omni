package main

import (
	"bytes"
	"encoding/json"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// Read the document without calling quit: a crash gets no final save.
func TestTaskRecovery(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	item := send(t, a, tt, "edit the report")
	read := func() []byte {
		t.Helper()
		data, ok, err := a.lib.store.Documents().Get(t.Context(), tasksKey)
		if err != nil || !ok {
			t.Fatalf("checkpoint missing: %v", err)
		}
		return data
	}
	change(a, item, func(s *harness.Snapshot) { s.ID = "assigned-later" })
	if !bytes.Contains(read(), []byte(`"session":"assigned-later"`)) {
		t.Fatal("the handshake did not save the session ID")
	}
	change(a, item, func(s *harness.Snapshot) {
		s.Steps = []harness.Step{{Tool: "edit", Input: "private-input"}}
		s.Todos = []harness.Todo{{Text: "edit", Status: "in_progress"}}
		s.Agents = []string{"child"}
	})
	change(a, item, func(s *harness.Snapshot) {
		s.Steps = []harness.Step{{Tool: "edit", Done: true, Input: "private-input"}}
		s.Todos = []harness.Todo{{Text: "edit", Status: "completed"}}
		s.Said = []harness.Said{{Text: "Updated the report."}}
	})
	change(a, item, func(s *harness.Snapshot) {
		s.State = harness.Asking
		s.Asks = []harness.Ask{{ID: "pending", Step: harness.Step{Input: "private-input"}}}
	})
	data := read()
	var saved []savedTask
	if err := json.Unmarshal(data, &saved); err != nil || len(saved) != 1 || saved[0].State != harness.Asking || bytes.Contains(data, []byte("private-input")) {
		t.Fatalf("checkpoint: %s, %v", data, err)
	}
	b, _, runs := newTasksApp(t)
	if err := b.lib.store.Documents().Put(t.Context(), tasksKey, data); err != nil {
		t.Fatal(err)
	}
	b.tasks.loaded = false
	b.openTasks()
	restored := b.task(item.id)
	if restored == nil || restored.run != nil || len(*runs) != 0 {
		t.Fatal("expected a restored, idle task")
	}
	s := restored.snap
	if s.State != taskInterrupted || s.CompletedTodos() != 1 || len(s.Steps) != 1 || !s.Steps[0].Done || len(s.Asks) != 0 || !slices.Contains(restored.sessions, "child") {
		t.Fatalf("restored: %+v", s)
	}
	view := buildTaskViewState(i18n.CurrentTranslator(), b.taskInput(restored, time.Now()))
	if view.Status != "Result unconfirmed" || view.Progress != "Last update · Updated the report." || view.Give != "" || s.Result != "" || view.CanInsert || !view.CanContinue || view.Running || view.Note == "" {
		t.Fatalf("card: %+v", view)
	}
	b.continueTask(item.id)
	b.continueTask(item.id)
	if len(*runs) != 1 {
		t.Fatalf("%d sessions started", len(*runs))
	}
	run := (*runs)[0]
	if run.cfg.ID != "assigned-later" || run.cfg.Dir != item.dir || len(run.said) != 1 || run.said[0].words == "edit the report" {
		t.Fatalf("resumed %+v", run)
	}
}

func TestTaskRecoveryBeforeFirstStep(t *testing.T) {
	a, _, runs := newTasksApp(t)
	s := savedTask{ID: "task", Dir: a.tasksDir(), Words: []string{"send the report"}, State: harness.Working}
	item := s.item()
	a.tasks.items = []*taskItem{item}
	view := buildTaskViewState(i18n.CurrentTranslator(), a.taskInput(item, time.Now()))
	a.continueTask(item.id)
	if view.CanContinue || len(*runs) != 0 {
		t.Fatal("continued without a session")
	}
	s.Session = "s1"
	a.tasks.items = []*taskItem{s.item()}
	// A saved session must not silently restart in a newly made empty folder.
	a.continueTask(item.id)
	if len(*runs) != 0 || a.tasks.problem == nil {
		t.Fatal("resumed without the original folder")
	}
	if err := os.MkdirAll(s.Dir, 0700); err != nil {
		t.Fatal(err)
	}
	a.continueTask(item.id)
	if len(*runs) != 1 || (*runs)[0].cfg.ID != "s1" || (*runs)[0].said[0].words == "send the report" {
		t.Fatal("replayed the original request or did not resume the saved session")
	}
	for _, saved := range []savedTask{{State: harness.Stopping}, {State: harness.Stopped, Reason: "quit"}, {State: "unknown"}} {
		if saved.item().snap.State != taskInterrupted {
			t.Errorf("misreported %+v", saved)
		}
	}
	if (savedTask{State: harness.Stopped}).item().snap.State != harness.Stopped {
		t.Error("lost a confirmed stop")
	}
}

func TestTaskRecoveryAfterSubmission(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	item := send(t, a, tt, "send the report")
	for _, snap := range []harness.Snapshot{
		{State: harness.Failed, Reason: harness.ReasonFollowUp},
		{State: harness.Stopped, Steps: []harness.Step{{Tool: "voxt_browser", Done: true}}},
		{State: harness.Failed, Reason: harness.ReasonNetwork, Steps: []harness.Step{{Tool: "voxt_computer", Failed: true}}},
		{State: taskInterrupted, Steps: []harness.Step{{Tool: "voxt_browser"}}},
	} {
		snap.ID, snap.Words = "session", []string{"send the report"}
		change(a, item, func(now *harness.Snapshot) { *now = snap })
		view := cardOf(item.snap)
		if view.CanContinue || view.Note == "" || view.Problem != nil && view.Problem.Action == taskFixContinue {
			t.Fatalf("unsafe retry for %+v", snap)
		}
		a.continueTask(item.id) // a stale click cannot act, either
		if len(*runs) != 1 || len((*runs)[0].said) != 1 {
			t.Fatal("resubmitted an action without new instructions")
		}
	}
	item.snap.Steps[0].Passive = true
	if saved := item.saved(time.Now()).item(); !cardOf(saved.snap).CanContinue {
		t.Fatal("a screen read prevented resume after restart")
	}
}

func TestTaskRecoveryRespectsHistory(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	item := send(t, a, tt, "started before disabling")
	late := a.savingTasks()
	a.updateSettings(func(s *settings.Settings) { s.Privacy.KeepHistory = false })
	late()
	private := send(t, a, tt, "started while disabled")
	docs := a.lib.store.Documents()
	if _, ok, err := docs.Get(t.Context(), tasksKey); ok || err != nil {
		t.Fatalf("checkpoint with history off: %v", err)
	}
	a.updateSettings(func(s *settings.Settings) { s.Privacy.KeepHistory = true })
	answer(a, item, "private")
	answer(a, private, "private")
	send(t, a, tt, "public")
	data, _, err := docs.Get(t.Context(), tasksKey)
	if err != nil || bytes.Contains(data, []byte("started ")) || bytes.Contains(data, []byte("private")) || !bytes.Contains(data, []byte("public")) {
		t.Fatalf("after enabling history: %s, %v", data, err)
	}
}

// The session can be established just before quit, before watchTask posts it.
func TestTaskRecoveryOnQuit(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	item := send(t, a, tt, "check notes")
	run := item.run.(*fakeTask)
	run.mu.Lock()
	run.snap.ID = "at-quit"
	run.mu.Unlock()
	a.quit()
	data, ok, err := a.lib.store.Documents().Get(t.Context(), tasksKey)
	if err != nil || !ok || !bytes.Contains(data, []byte(`"session":"at-quit"`)) {
		t.Fatalf("lost the latest session: %s, %v", data, err)
	}
}

func TestTaskRecoveryWhileHistoryIsCleared(t *testing.T) {
	a, _, _ := newTasksApp(t)
	docs := a.lib.store.Documents()
	if err := docs.Put(t.Context(), tasksKey, []byte(`[{"id":"old","state":"working"}]`)); err != nil {
		t.Fatal(err)
	}
	a.tasks.loaded = false
	var pending []func()
	a.postQueue = func(f func()) { pending = append(pending, f) }
	a.openTasks()
	a.postQueue = nil
	a.updateSettings(func(s *settings.Settings) { s.Privacy.KeepHistory = false })
	a.updateSettings(func(s *settings.Settings) { s.Privacy.KeepHistory = true })
	for _, f := range pending {
		f()
	}
	if a.task("old") != nil {
		t.Fatal("an outstanding read brought back cleared history")
	}
}

func TestTaskProgressIsNotAnAnswer(t *testing.T) {
	for _, state := range []harness.State{harness.Stopped, harness.Failed, harness.Waiting} {
		item := taskItem{snap: harness.Snapshot{
			State: state, StoppedProcesses: state == harness.Stopped, Words: []string{"check"},
			Steps: []harness.Step{{Tool: "read", Detail: "note.txt", Done: true}},
			Said:  []harness.Said{{Text: "Checking the file"}},
		}}
		saved := item.saved(time.Now())
		if saved.Message != "" || saved.Progress == "" {
			t.Fatalf("checkpoint: %+v", saved)
		}
		for _, snap := range []harness.Snapshot{item.snap, saved.item().snap} {
			v := buildTaskViewState(i18n.CurrentTranslator(), taskStateInput{Snapshot: snap, CanInsert: true})
			if state == harness.Stopped && v.Note == "" {
				t.Fatal("missing process status")
			}
			if v.Give != "" || v.CanInsert || v.Progress != "Last update · Checking the file" || v.Step == "" || snap.Result != "" {
				t.Fatalf("card: %+v", v)
			}
		}
	}
	old := savedTask{State: harness.Stopped, Message: "Working"}.item()
	if old.snap.Result != "" || len(old.snap.Said) != 1 {
		t.Fatal("legacy progress treated as a result")
	}
}

func TestTaskResumeFromStoppedCard(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	a.prefs.Features.TaskComputer = true
	const request = "Use Firefox to review notes"
	item := send(t, a, tt, request)
	change(a, item, func(s *harness.Snapshot) {
		s.State, s.Reason, s.Ended = harness.Stopped, harness.ReasonBudget, time.Now()
		s.Said = []harness.Said{{Text: "Reviewing notes"}}
	})
	panel := openListedTask(t, a, tt, item)
	if hasExact(panel, "Copy") || !has(panel, "Last update") {
		t.Fatal(panel.Texts())
	}
	click(t, panel, "Resume task")
	frames(panel)
	if len(*runs) != 1 || len((*runs)[0].said) != 2 {
		t.Fatal("resume did not reuse the stopped conversation")
	}
	want := harness.ResumeFrom(request)
	if run := (*runs)[0]; run.resume != want || strings.Contains(run.said[1].words, request) {
		t.Fatal("resume lost the browser restriction or replayed the action")
	}
	// Steering is visible after a crash, but it did not choose the browser.
	a.tasks.to, a.tasksUI.draft = item.id, "Only titles"
	a.sendTask()
	frames(panel)
	data, err := json.Marshal(item.saved(time.Now()))
	if err != nil {
		t.Fatal(err)
	}
	var saved savedTask
	if err := json.Unmarshal(data, &saved); err != nil {
		t.Fatal(err)
	}
	restored := saved.item()
	if !slices.Equal(restored.snap.Words, []string{"Only titles"}) {
		t.Fatal(restored.snap.Words)
	}
	a.tasks.items = []*taskItem{restored}
	a.continueTask(restored.id)
	if len(*runs) != 2 || (*runs)[1].resume != want {
		t.Fatal("second resume lost the browser restriction")
	}
	answer(a, restored, "Done")
	if !ownChromeHere {
		return // Windows: Safari and Firefox are both Voxt's browser, so the next turn chooses none other
	}
	const next = "Use Safari to review orders"
	a.tasks.to, a.tasksUI.draft = restored.id, next
	a.sendTask()
	change(a, restored, func(s *harness.Snapshot) {
		s.State, s.Ended = harness.Stopped, time.Now()
		s.Said = []harness.Said{{Text: "Reviewing orders"}}
	})
	a.continueTask(restored.id)
	if (*runs)[1].resume != harness.ResumeFrom(next) {
		t.Fatal("new turn kept the previous browser restriction")
	}
}

func TestTaskResumeRechecksBrowser(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	a, _, runs := newTasksApp(t)
	if err := os.MkdirAll(a.tasksDir(), 0700); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		words   string
		enabled bool
		hint    string
	}{
		{"Check Gmail in Safari", false, "Turn on"},
		{"用我的 Chrome 看看订单", true, "not connected to your Chrome"},
	} {
		if tc.enabled && !ownChromeHere {
			continue // Windows has no Chrome of the user's for tasks: Voxt's browser serves
		}
		a.prefs.Features.TaskComputer = tc.enabled
		s := savedTask{ID: "task", Session: "s1", Dir: a.tasksDir(), Words: []string{tc.words}, State: harness.Working}
		a.tasks.items = []*taskItem{s.item()}
		a.continueTask(s.ID)
		if len(*runs) != 0 || a.tasks.problem == nil || !strings.Contains(a.tasks.problem.Text, tc.hint) {
			t.Fatalf("%s: resumed without a usable route, runs %d, problem %+v", tc.words, len(*runs), a.tasks.problem)
		}
	}
}

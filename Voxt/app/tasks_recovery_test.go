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
	if view.Status != "Result unconfirmed" || view.Lead != "Updated the report." || view.CanInsert || !view.CanContinue || view.Running || view.Note == "" {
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

func TestTaskRecoveryRequiresReviewAfterSubmission(t *testing.T) {
	for _, step := range []harness.Step{
		{Tool: "write"},
		{Tool: "edit", Done: true, Failed: true},
		{Tool: "apply_patch", Denied: true},
		{Tool: "send_email", Done: true},
		{Tool: "send_mail", Failed: true},
		{Tool: "voxt_browser", Input: `{"action":"click","label":"Send"}`, Failed: true},
		{Tool: "voxt_computer", Input: `{"action":"invoke"}`},
		{Tool: "voxt_browser"},
		{Tool: "bash", Input: `{"command":"post-report"}`},
		{Tool: "third_party_submit", Done: true},
	} {
		for _, state := range []harness.State{harness.Stopped, harness.Failed, taskInterrupted} {
			s := harness.Snapshot{State: state, ID: "session", Reason: harness.ReasonNetwork, Steps: []harness.Step{step}}
			view := cardOf(s)
			if view.CanContinue || view.Note == "" || state == harness.Failed && (view.Problem == nil || view.Problem.Button != "Review before retrying") {
				t.Fatalf("unsafe retry for %s %s", step.Tool, state)
			}
		}
	}
	a, tt, runs := newTasksApp(t)
	item := send(t, a, tt, "send the report")
	change(a, item, func(s *harness.Snapshot) {
		s.Steps = []harness.Step{{Tool: "send_email", Failed: true}}
		s.State, s.Reason, s.Ended = harness.Failed, harness.ReasonNetwork, time.Now()
	})
	a.fixTask(item.id, taskFixContinue)
	a.continueTask(item.id)
	if len(*runs) != 1 || len((*runs)[0].said) != 1 || a.tasks.to != item.id || a.tasksUI.draft != "" {
		t.Fatal("retry replayed a submission or prefilled the original instruction")
	}
}

func TestTaskRetryMissingSource(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	a.tasks.selection = taskSelection{Text: "private selection", files: &taskFiles{names: "private-file.csv", text: "private contents"}}
	item := send(t, a, tt, "summarize this")
	change(a, item, func(s *harness.Snapshot) {
		s.State, s.Reason, s.Ended = harness.Failed, harness.ReasonNetwork, time.Now()
	})
	data, err := json.Marshal(item.saved(time.Now()))
	if err != nil || bytes.Contains(data, []byte("private")) {
		t.Fatalf("source leaked: %s %v", data, err)
	}
	var saved savedTask
	if err := json.Unmarshal(data, &saved); err != nil {
		t.Fatal(err)
	}
	a.leaveTaskRun(item)
	restored := saved.item()
	a.tasks.items = []*taskItem{restored}
	a.continueTask(restored.id)
	if len(*runs) != 1 || a.tasks.to != restored.id {
		t.Fatal("retried without the source instead of opening the draft")
	}
	view := buildTaskViewState(i18n.CurrentTranslator(), a.taskInput(restored, time.Now()))
	if view.CanContinue || view.Problem == nil || view.Problem.Button != "Add source again" {
		t.Fatalf("missing source not explained: %+v", view.Problem)
	}
	a.tasks.selection.Text = "replacement text"
	a.tasksUI.draft = "summarize this"
	a.sendTask()
	if len(*runs) != 2 || !bytes.Contains([]byte((*runs)[1].said[0].context), []byte("replacement text")) {
		t.Fatal("explicit replacement was not delivered")
	}
}

func TestTaskRetryWithAdditionalSource(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	item := send(t, a, tt, "compare the rows")
	a.talkToTask(item.id)
	a.tasks.selection.Text = "second set of rows"
	a.tasksUI.draft = "include this too"
	a.sendTask()
	change(a, item, func(s *harness.Snapshot) {
		s.State, s.Reason, s.Ended = harness.Failed, harness.ReasonNetwork, time.Now()
	})
	a.continueTask(item.id)
	if len(*runs) != 1 || len((*runs)[0].said) != 2 || a.tasks.to != item.id {
		t.Fatal("retried a combined request without its second source")
	}
}

func TestTaskUnconfirmedDeliveryNeedsReview(t *testing.T) {
	for _, reason := range []harness.Reason{harness.ReasonFollowUp, harness.ReasonStop} {
		s := harness.Snapshot{State: harness.Failed, ID: "session", Reason: reason, Words: []string{"send report", "change recipient"}}
		view := cardOf(s)
		if view.CanContinue || view.Note == "" || view.Problem == nil || view.Problem.Action != taskFixContinue || view.Problem.Button != "Review before retrying" {
			t.Fatalf("unsafe recovery for %s: %+v", reason, view.Problem)
		}
		a, tt, runs := newTasksApp(t)
		item := send(t, a, tt, "send report")
		change(a, item, func(now *harness.Snapshot) { *now = s })
		a.continueTask(item.id)
		if len(*runs) != 1 || len((*runs)[0].said) != 1 || a.tasks.to != item.id || a.tasksUI.draft != "" {
			t.Fatal("replayed instructions without a confirmed outcome", reason)
		}
	}
}

func TestTaskMissingSourceAfterUnconfirmedFollowUp(t *testing.T) {
	s := harness.Snapshot{State: harness.Failed, Reason: harness.ReasonFollowUp, Words: []string{"send the file", "change the recipient"}}
	view := buildTaskViewState(i18n.CurrentTranslator(), taskStateInput{ID: "t", Snapshot: s, MissingSource: true, Now: time.Now()})
	if view.CanContinue || view.Problem == nil || view.Problem.Button != "Review before retrying" || !strings.Contains(view.Note, "If you continue") || strings.Contains(view.Note, "repeat your request") {
		t.Fatalf("missing source hid an uncertain delivery: %q %+v", view.Note, view.Problem)
	}
}

func TestTaskReviewLocalDictation(t *testing.T) {
	s := harness.Snapshot{Steps: []harness.Step{{Tool: screenTool, Done: true, Failed: true, Dictation: true}}}
	if taskNeedsReview(s, true) || !taskNeedsReview(s, false) {
		t.Fatal("only an unused local dictation field permits a retry")
	}
	s.Steps = append(s.Steps, harness.Step{Tool: screenTool, Done: true, Failed: true, Detail: "type_text"})
	if !taskNeedsReview(s, true) {
		t.Fatal("another screen action still requires review")
	}
}

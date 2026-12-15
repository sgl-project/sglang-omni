package main

// The tasks, kept between starts of Voxt (document tasks:list): what was
// asked, the answer and the session to go on in. They are
// kept as the history is: not with Settings → Privacy → Keep history off.

import (
	"context"
	"encoding/json"
	"errors"
	"log"
	"slices"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

const (
	// Voxt closed before the outcome was known. Only a user can resume it.
	taskInterrupted harness.State = "interrupted"
	tasksKey                      = "tasks:list"
	// tasksKept is how many are kept, the newest: enough to find last
	// month's by a search of the page.
	tasksKept = 300
	tasksIO   = 5 * time.Second
)

// savedTask is a task in the document. Prompt and Added are its words in
// documents of before a task had turns.
type savedTask struct {
	ID      string `json:"id"`
	Dir     string `json:"dir"`
	Session string `json:"session,omitempty"`
	// Sessions are all its conversations, its subagents' too.
	Sessions []string       `json:"sessions,omitempty"`
	Turns    []taskTurn     `json:"turns,omitempty"`
	Words    []string       `json:"words,omitempty"`
	Prompt   string         `json:"prompt,omitempty"`
	Added    []string       `json:"added,omitempty"`
	State    harness.State  `json:"state"`
	Reason   harness.Reason `json:"reason,omitempty"`
	Tokens   int            `json:"tokens,omitempty"`
	Todos    []harness.Todo `json:"todos,omitempty"`
	Steps    []harness.Step `json:"steps,omitempty"`   // without their inputs
	Message  string         `json:"message,omitempty"` // its answer, or what it said last
	Error    string         `json:"error,omitempty"`
	Started  time.Time      `json:"started"`
	Ended    time.Time      `json:"ended"`
	// Files are what its last turn changed in Dir.
	Files []foldersnap.Change `json:"files,omitempty"`
}

// record keeps the latest turn, including updates queued when Voxt closes.
func (item *taskItem) record(snap harness.Snapshot) {
	if snap.State == harness.Stopped {
		if done := snap.CompletedTodos(); done > 0 {
			snap.Result = i18n.T("Plan progress: %d of %d steps completed.", done, len(snap.Todos))
		}
		if snap.StoppedProcesses {
			snap.Result = strings.TrimSpace(snap.Result + " " + i18n.T("Background processes started this turn also stopped."))
		}
	}
	old := item.snap
	again := !taskBegan(old) && strings.Join(old.Words, "\n") == strings.Join(snap.Words, "\n") // continueTask
	if !snap.Started.Equal(old.Started) && len(old.Words) > 0 && !again {                       // the next turn began
		item.turns = append(item.turns, taskTurn{Words: old.Words, Result: old.Result})
	}
	item.snap = snap
	item.know(snap)
}

// Checkpoint progress and session IDs, not token counts or UI refreshes.
func taskProgressChanged(old, now harness.Snapshot) bool {
	return old.ID != now.ID || old.State != now.State || !old.Started.Equal(now.Started) ||
		!slices.Equal(old.Words, now.Words) || !slices.Equal(old.Agents, now.Agents) ||
		!slices.Equal(old.Todos, now.Todos) || !slices.Equal(old.Steps, now.Steps) ||
		len(old.Said) != len(now.Said)
}

// For an unfinished turn Ended is the checkpoint time, not a confirmed stop.
func (item *taskItem) saved(now time.Time) savedTask {
	snap := item.snap
	s := savedTask{ID: item.id, Dir: item.dir, Session: snap.ID, Sessions: item.sessions, Turns: item.turns, Words: snap.Words, State: snap.State, Reason: snap.Reason, Tokens: snap.Tokens, Todos: snap.Todos, Message: snap.Result, Started: snap.Started, Ended: snap.Ended, Files: item.files}
	if snap.State.Busy() {
		s.Ended = now
	}
	if n := len(snap.Said); n > 0 && s.Message == "" {
		s.Message = snap.Said[n-1].Text
	}
	if snap.Err != nil {
		s.Error = snap.Err.Error()
	}
	for _, step := range snap.Steps {
		step.Input = "" // it can be long, and the page shows only requests' inputs
		s.Steps = append(s.Steps, step)
	}
	return s
}

// item is the task as it was kept: without a conversation, until the user
// says something to it (sayToTask).
func (s savedTask) item() *taskItem {
	snap := harness.Snapshot{ID: s.Session, Words: s.Words, State: s.State, Reason: s.Reason, Tokens: s.Tokens, Todos: s.Todos, Steps: s.Steps, Result: s.Message, Started: s.Started, Ended: s.Ended}
	if s.Prompt != "" {
		snap.Words = append([]string{s.Prompt}, s.Added...)
	}
	switch s.State {
	case "done":
		snap.State = harness.Waiting // legacy completed turns
	case harness.Waiting, harness.Failed:
	case harness.Stopped:
		if s.Reason == "quit" { // older versions assumed a confirmed stop
			snap.State = taskInterrupted
		}
	default:
		snap.State = taskInterrupted
	}
	if s.Error != "" {
		snap.Err = errors.New(s.Error)
	}
	item := &taskItem{id: s.ID, dir: s.Dir, turns: s.Turns, snap: snap, sessions: s.Sessions, files: s.Files}
	item.know(snap) // one kept before Sessions were
	return item
}

// openTasks restores history at startup or when Tasks is first enabled.
func (a *app) openTasks() {
	if a.lib == nil || a.lib.store == nil {
		return
	}
	keep := a.prefs.Privacy.KeepHistory
	if !keep {
		a.saveTasks() // discard a stale document without opening it
	}
	if !a.prefs.Features.TasksOn {
		return
	}
	docs := a.lib.store.Documents()
	a.async(func() {
		ctx, cancel := context.WithTimeout(context.Background(), tasksIO)
		defer cancel()
		var kept []savedTask
		var err error
		if keep {
			var data []byte
			var ok bool
			data, ok, err = docs.Get(ctx, tasksKey)
			if err == nil && ok {
				err = json.Unmarshal(data, &kept)
			}
		}
		_, missing := a.harnessBinary() // not the key: the Keychain may ask the user
		a.post(func() {
			a.tasks.found = a.tasks.found || missing == nil
			if err != nil || a.tasks.loaded { // history cleared while reading
				return
			}
			started := len(a.tasks.items) > 0
			for _, s := range kept {
				if a.task(s.ID) == nil {
					a.tasks.items = append(a.tasks.items, s.item()) // after this run's
				}
			}
			a.tasks.loaded = true
			if started {
				a.saveTasks() // a task started before the read finished
			}
		})
	})
}

// tasksDocument is the document for the tasks now; nil: nothing is kept.
func (a *app) tasksDocument() []savedTask {
	if !a.prefs.Privacy.KeepHistory {
		return nil
	}
	kept, now := []savedTask{}, time.Now()
	for _, item := range a.tasks.items {
		if !item.private && len(kept) < tasksKept {
			kept = append(kept, item.saved(now))
		}
	}
	return kept
}

// saveTasks stores the tasks in the background.
func (a *app) saveTasks() { a.async(a.savingTasks()) }

// Only an explicit deletion may replace a list that has not been read.
func (a *app) savingTasks() func() {
	if !a.prefs.Privacy.KeepHistory {
		a.tasks.loaded = true // an explicit discard takes precedence over an outstanding read
		for _, item := range a.tasks.items {
			item.private = true
		}
	}
	if a.lib == nil || a.lib.store == nil || !a.tasks.loaded {
		return func() {}
	}
	kept := a.tasksDocument()
	saves := &a.tasks.saves
	saves.next++ // main thread only; never wait for a disk write here
	seq := saves.next
	docs := a.lib.store.Documents()
	return func() {
		saves.mu.Lock()
		defer saves.mu.Unlock()
		if seq < saves.written {
			return
		}
		saves.written = seq // never let a stale save restore history after a deletion
		var data []byte
		if kept != nil {
			var err error
			if data, err = json.Marshal(kept); err != nil {
				return
			}
		}
		if err := writeTasks(docs, data); err != nil {
			log.Printf("tasks: could not save history: %v", err)
		}
	}
}

// writeTasks puts the document, or removes it for nil.
func writeTasks(docs interface {
	Put(ctx context.Context, key string, doc []byte) error
	Delete(ctx context.Context, key string) error
}, data []byte) error {
	ctx, cancel := context.WithTimeout(context.Background(), tasksIO)
	defer cancel()
	if data == nil {
		return docs.Delete(ctx, tasksKey)
	}
	return docs.Put(ctx, tasksKey, data)
}

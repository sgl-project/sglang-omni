package main

// The tasks, kept between starts of Voxt (document tasks:list): what was
// asked, the answer and the session to go on in. They are
// kept as the history is: not with Settings → Privacy → Keep history off.

import (
	"context"
	"encoding/json"
	"errors"
	"log"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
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
	Name    string             `json:"name,omitempty"`
	Model   settings.TaskModel `json:"model,omitzero"`
	SGLive  bool               `json:"sglive,omitempty"`
	ID      string             `json:"id"`
	Dir     string             `json:"dir"`
	Session string             `json:"session,omitempty"`
	// Sessions are all its conversations, its subagents' too.
	Sessions        []string       `json:"sessions,omitempty"`
	Turns           []taskTurn     `json:"turns,omitempty"`
	ResumeTurn      int            `json:"resume_turn,omitempty"`
	Words           []string       `json:"words,omitempty"`
	Prompt          string         `json:"prompt,omitempty"`
	Added           []string       `json:"added,omitempty"`
	State           harness.State  `json:"state"`
	Reason          harness.Reason `json:"reason,omitempty"`
	Tokens          int            `json:"tokens,omitempty"`
	TurnTokens      int            `json:"turn_tokens,omitempty"`
	TurnAgentTokens int            `json:"turn_agent_tokens,omitempty"`
	Todos           []harness.Todo `json:"todos,omitempty"`
	Steps           []harness.Step `json:"steps,omitempty"`   // without their inputs
	Message         string         `json:"message,omitempty"` // final reply or a legacy checkpoint
	Progress        string         `json:"progress,omitempty"`
	Error           string         `json:"error,omitempty"`
	Started         time.Time      `json:"started"`
	Ended           time.Time      `json:"ended"`
	// Service cleanup is independent of the model reply.
	StoppedProcesses bool `json:"stopped_processes,omitempty"`
	// Files are what its last turn changed in Dir.
	Files  []foldersnap.Change `json:"files,omitempty"`
	NoDiff bool                `json:"no_diff,omitempty"`
}

// record keeps the latest turn, including updates queued when Voxt closes.
func (item *taskItem) record(snap harness.Snapshot) {
	resumed := !item.resumeStarted.IsZero() && item.resumeStarted.Equal(snap.Started)
	if resumed && len(snap.Words) > 0 {
		snap.Words = snap.Words[1:]
	}
	old := item.snap
	again := !taskBegan(old) && strings.Join(old.Words, "\n") == strings.Join(snap.Words, "\n") // continueTask
	if !snap.Started.Equal(old.Started) && (len(old.Words) > 0 || old.Result != "") && !again { // the next turn began
		item.turns = append(item.turns, taskTurn{Words: old.Words, Result: old.Result, NoDiff: item.noDiff})
	}
	if !snap.Started.Equal(old.Started) {
		if resumed && !item.sglive && item.resumeTurn == 0 {
			item.resumeTurn = len(item.turns)
		}
		item.noDiff = false
		item.followedSteps = 0
	} else if len(snap.Words) > len(old.Words) {
		item.followedSteps = len(old.Steps)
	}
	item.snap = snap
	if item.currentMail() == nil {
		item.mailEdit = nil
	}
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
	s := savedTask{Name: item.name, SGLive: item.sglive, Model: item.model, ID: item.id, Dir: item.dir, Session: snap.ID, Sessions: item.sessions, Turns: item.turns, Words: snap.Words, State: snap.State, Reason: snap.Reason, Tokens: snap.Tokens, TurnTokens: snap.TurnTokens, TurnAgentTokens: snap.TurnAgentTokens, Todos: snap.Todos, Message: snap.Result, Started: snap.Started, Ended: snap.Ended, Files: item.files, NoDiff: item.noDiff}
	s.StoppedProcesses = snap.StoppedProcesses
	s.ResumeTurn = item.resumeTurn
	if snap.State.Busy() {
		s.Ended = now
	}
	if n := len(snap.Said); n > 0 && s.Message == "" {
		s.Progress = snap.Said[n-1].Text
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
	snap := harness.Snapshot{ID: s.Session, Words: s.Words, State: s.State, Reason: s.Reason, Tokens: s.Tokens, TurnTokens: s.TurnTokens, TurnAgentTokens: s.TurnAgentTokens, Todos: s.Todos, Steps: s.Steps, Result: s.Message, Started: s.Started, Ended: s.Ended}
	snap.StoppedProcesses = s.StoppedProcesses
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
	// Older checkpoints stored the last progress update in the answer
	// field. Never carry it forward as a completed reply after a restart.
	if snap.State != harness.Waiting && s.Progress == "" {
		s.Progress, snap.Result = snap.Result, ""
	}
	if s.Progress != "" {
		snap.Said = []harness.Said{{Text: s.Progress}}
	}
	if s.Error != "" {
		snap.Err = errors.New(s.Error)
	}
	item := &taskItem{name: s.Name, sglive: s.SGLive, model: s.Model, id: s.ID, dir: s.Dir, turns: s.Turns, snap: snap, sessions: s.Sessions, files: s.Files, noDiff: s.NoDiff}
	item.resumeTurn = s.ResumeTurn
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
		a.saveTasks()
	}
	// Keep session IDs available for Clear History even with Tasks off.
	enabled := a.prefs.Features.TasksOn
	restore := keep && !a.tasks.loaded
	docs, home := a.lib.store.Documents(), a.taskHome()
	a.async(func() {
		var kept []savedTask
		var err error
		if restore {
			kept, err = readTasks(docs)
		}
		found := false
		if enabled {
			_, missing := a.harnessBinary()
			found = missing == nil
		}
		items := make([]*taskItem, 0, len(kept))
		for _, s := range kept {
			item := s.item()
			_, versionErr := harness.VersionDir(home, s.Session)
			item.snap.HasVersions = versionErr == nil
			items = append(items, item)
		}
		a.post(func() {
			a.tasks.found = a.tasks.found || found
			if err != nil || a.tasks.loaded { // history cleared while reading
				return
			}
			started := len(a.tasks.items) > 0
			for _, item := range items {
				if a.task(item.id) == nil {
					a.tasks.items = append(a.tasks.items, item) // after this run's
				}
			}
			a.tasks.loaded = true
			a.buildTrayMenu()
			if a.pruneTasks(time.Now()) || started {
				a.saveTasks()
			}
		})
	})
}

func readTasks(docs store.Documents) ([]savedTask, error) {
	ctx, cancel := context.WithTimeout(context.Background(), tasksIO)
	defer cancel()
	data, ok, err := docs.Get(ctx, tasksKey)
	if err != nil || !ok {
		return nil, err
	}
	var kept []savedTask
	err = json.Unmarshal(data, &kept)
	return kept, err
}

// Invalidate a delayed read now. The first writer through the save lock
// must still collect the old conversation IDs before replacing the list.
func (a *app) discardUnreadTasks() {
	if !a.tasks.loaded {
		a.tasks.loaded = true
		a.tasks.discardBefore = a.tasks.saves.next + 1
	}
}

// tasksDocument is the document for the tasks now; nil: nothing is kept.
func (a *app) tasksDocument() []savedTask {
	if !a.prefs.Privacy.KeepHistory {
		return nil
	}
	kept, now := []savedTask{}, time.Now()
	for _, item := range a.tasks.items {
		if !item.private {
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
		a.discardUnreadTasks()
		for _, item := range a.tasks.items {
			item.private = true
		}
	}
	if a.lib == nil || a.lib.store == nil || !a.tasks.loaded {
		return func() {}
	}
	a.pruneTasks(time.Now())
	kept := a.tasksDocument()
	discardBefore := a.tasks.discardBefore
	sessions := filepath.Join(a.harnessDir(), "home", "sessions")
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
		if saves.written < discardBefore {
			old, err := readTasks(docs)
			if err != nil {
				log.Printf("tasks: could not read history for deletion: %v", err)
				return
			}
			var ids []string
			for _, s := range old {
				ids = append(ids, s.item().sessions...)
			}
			forgetConversations(sessions, ids)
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

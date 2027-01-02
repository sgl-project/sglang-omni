package main

// Each task keeps one dsh conversation. The Tasks page and floating
// panel share a draft until the user sends it. Later requests go to the
// same session. After each turn the user can copy or insert the result.
//
// Voxt uses the desktop runtime with its own home under the data folder.
// The model key comes from the Keychain.

import (
	"context"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

const (
	tasksPath = "/tasks"
	// tasksSettingsPath is their settings (settings_tasks.go).
	tasksSettingsPath = "/settings/tasks"
	// tasksQuit is how long quitting waits for the tasks to end.
	tasksQuit = 5 * time.Second
	// taskSelectionRunes bounds the selected text a task takes along.
	taskSelectionRunes = 8000
	// tasksAwake is how many tasks at rest keep their dsh: the next words
	// then begin in 1.4 s, and in 3.6 s with a new process. The others'
	// end, the longest at rest first; their next words start one again.
	tasksAwake = 3
)

// taskRun is a task's conversation: a *harness.Session, or a test's.
type taskRun interface {
	Start()
	SayWithBackup(words, context, backupDir string, resume harness.ResumeFrom) error
	Answer(ask string, answers map[string]string) error
	Allow(ask string, yes bool) error
	AllowMore(ask string) error
	Holds() bool
	Revoke()
	Stop()
	Close()
	InUse() bool
	Services() ([]harness.Service, error)
	StopService(harness.Service) error
	Snapshot() harness.Snapshot
	Changes() <-chan struct{}
}

// taskItem is a task of the page: a conversation, with what it does now
// or did last (snap) and its earlier turns.
type taskItem struct {
	delegation    *vocodeJob
	background    bool // A quick task stays out of the next recording until explicitly reopened.
	mailEdit      *taskMailEdit
	id, dir, name string
	model         settings.TaskModel
	turns         []taskTurn
	snap          harness.Snapshot
	sglive        bool
	// sessions are the conversations dsh keeps of it (tasks_forget.go).
	sessions      []string
	private       bool   // never save this conversation, even if history is turned back on
	context       string // sent with the first words of the last turn
	followedSteps int    // steps already present when a follow-up was sent
	// Insert needs both the app and the helper’s original field and selection.
	// Neither is saved with the task.
	target             proto.App
	field              string
	did                *sgliveDid // for said; nil: not known (tasks_sglive_did.go)
	said               []string   // the user's last words
	inserting, sending bool       // Insert is on its way, or the user's words are
	sendStopped        bool       // Stop took precedence before the words reached the runtime.
	resumeStarted      time.Time  // first words of this turn are a generated resume request
	resumeTurn         int        // one-based index in turns of the original request, zero for a new task turn
	waitingDraft       *waitingTaskDraft
	unseen             bool            // a result or failure the panel hasn't shown yet
	sleeping           <-chan struct{} // closes after idle cleanup releases this run
	// run is nil for a task of an earlier run of Voxt, until it is said
	// something. Closing gone ends its watchTask.
	run         taskRun
	permissions taskPermissions
	keyVersion  uint64
	gone        chan struct{}
	pathChecks  map[string]*taskPathCheck
	// before is the folder as the last turn began, nil when it was not
	// looked at, and files what that turn changed there (tasks_files.go).
	noDiff     bool // a completed comparison found no changes for this turn
	before     *taskFolderScan
	files      []foldersnap.Change
	finderOnly map[string]bool
	undo       taskUndo
	services   *taskServices
}

// taskTurn is an earlier turn: what the user said, and the answer.
type taskTurn struct {
	Words  []string `json:"words"`
	Result string   `json:"result"`
	NoDiff bool     `json:"no_diff,omitempty"`
}

type tasksState struct {
	localCovers   map[taskLocalCoverKey]taskCover
	covers        map[string]taskCover
	computerSetup taskComputerSetup
	tasks         tasksModel
	tasksUI       tasksLocalUI
	panel         taskPanel // tasks_panel.go
	// findHarness and newTaskRun replace internal/harness in tests.
	findHarness func() (string, error)
	newTaskRun  func(harness.Config) taskRun
}

// taskSelection is the text a draft takes along: selected in App, which
// need not be where its last words were spoken. Cut: it was longer than
// taskSelectionRunes, and Text is its beginning.
type taskSelection struct {
	Text, App string
	Cut       bool
}

type tasksModel struct {
	quick                  bool        // The current draft began with the task shortcut.
	items                  []*taskItem // the newest first
	sending                bool
	sendingTo              string            // A new task is not in items until its first send succeeds.
	sendingDraft           string            // words in flight, empty for Continue and Retry
	sendHeard              string            // the recording whose draft goes as it arrives
	problem                *taskFixViewState // why the last Send did not go, and what solves it
	keyVersion             uint64            // Reopen a conversation after its credential changes, between turns.
	checkID                uint64            // Ignore checks superseded by a new check or a saved key.
	missing, noKey, sglive bool              // sglive: tasks go to an SGLive gateway (tasks_sglive.go)
	found                  bool
	looked                 time.Time
	setup                  taskSetup // the download of DeepSeek Harness
	// An empty destination starts a new task. Insert uses the last spoken target.
	inputs    *taskInputs
	newDraft  *waitingTaskDraft // Unsent new task, including late speech.
	to        string
	selection taskSelection
	target    proto.App
	field     string
	home      proto.App // the app the user was in as they spoke
	spoken    bool      // even a missing input field supersedes the previous spoken target
	// heardFor is the task the words being spoken now are for, as the
	// shortcut was pressed.
	heardFor      string
	loaded        bool // the kept tasks were read (tasks_store.go)
	saves         snippetSaves
	discardBefore int            // First save after a clear that beat the startup read.
	forgets       sync.WaitGroup // deletions on their way
	// The shortcut can start Harness before the draft is sent.
	warm   taskRun
	warmAs harness.Config
}

// Voxt keeps task sessions and credentials separate from the desktop app.
func (a *app) harnessDir() string { return filepath.Join(a.dataDir(), "harness") }

// Only prewarm a new task after the user has acknowledged file access.
func (a *app) taskKeyPressed() {
	a.tasks.heardFor = a.taskListening()
	if a.tasks.heardFor == "" && a.prefs.Features.TaskTold {
		a.warmTask()
	}
}

// taskListening is the task that words spoken now are for: the one whose
// card is active (even when folded), then the draft, pending send or newest busy task.
func (a *app) taskListening() string {
	if a.panel.draft && a.panelVisible() && !a.tasks.sending {
		return a.tasks.to
	}
	if item := a.task(a.panel.current); item != nil && (!item.background || a.panel.open) && a.panelAvailable() && (a.panel.open || !a.tasks.sending && !a.hasTaskDraft()) {
		return item.id
	}
	if !a.tasks.sending && a.hasTaskDraft() || a.tasksWatched() && a.task(a.tasks.to) != nil {
		return a.tasks.to
	}
	if a.tasks.sendingTo != "" {
		return a.tasks.sendingTo
	}
	for _, item := range a.tasks.items {
		if !item.background && item.snap.State.Busy() {
			return item.id
		}
	}
	return ""
}

// taskSpoken shows spoken words for the user to check: nothing is sent as
// it was heard. They go after the words that wait already, else to the
// task to. The text that was selected in target goes along as context,
// which the draft shows and the user can take out.
func (a *app) taskSpoken(text, selection string, target proto.App, field, to string) {
	a.taskHeard(taskSpeech{text, selection, target, field, target}, to)
}

func (a *app) taskHeard(said taskSpeech, to string) {
	if a.keepLateSpeech(to, said) {
		return
	}
	draft := strings.TrimSpace(a.tasksUI.draft)
	if draft != "" && draft == a.tasks.sendingDraft {
		// These words start the next draft, with their own selection and task.
		a.tasks.to = to
		a.dropTaskSelection()
	} else if draft == "" {
		a.dropTaskSelection() // of words the user took out
		if a.tasks.to == "" {
			a.tasks.to = to
		}
	}
	next := a.currentTaskDraft()
	next.appendSpeech(said)
	a.showTaskDraft(next)
	if a.tasksWatched() {
		a.tasksUI.focusDraft = true
		return
	}
	if !a.prefs.Features.TaskTold && !a.tasks.setup.busy {
		a.tasksShown() // First use via shortcut skips warmup and the Tasks page.
	}
	a.panelSpokenDraft()
}

// talkToTask makes the draft the next words of task id; "": a new task's.
func (a *app) talkToTask(id string) {
	if !a.switchTaskDraft(id) {
		return
	}
	if id != a.tasks.to {
		a.tasks.problem = nil // The previous destination's send error no longer applies.
	}
	if item := a.task(id); item != nil {
		// Follow up on the Tasks page also selects the task for speech.
		item.background = false
	}
	a.tasks.to = id
	a.tasksUI.focusDraft = id != ""
	if a.panelVisible() {
		a.panelDraft()
	}
}

func (a *app) task(id string) *taskItem {
	for _, item := range a.tasks.items {
		if item.id == id {
			return item
		}
	}
	return nil
}

func (a *app) tasksDir() string {
	if dir := a.prefs.Features.TaskDir; dir != "" {
		return dir
	}
	return a.ownTasksDir()
}

// ownTasksDir is the folder Voxt makes for tasks; one the user chose
// must be there.
func (a *app) ownTasksDir() string { return filepath.Join(a.homeDir, "Voxt Tasks") }

func (a *app) dropTaskSelection() { a.tasks.selection = taskSelection{} }

// insertTaskAnswer puts what a task's answer gives where the user was
// when they spoke to it: that app comes back first, as for an answer
// card, and the task leaves the panel once it is in.
func (a *app) insertTaskAnswer(id string) {
	item := a.task(id)
	if item == nil || item.inserting || !a.canInsertTask(item) {
		return
	}
	item.inserting, a.panel.keyed = true, false // rule 4
	a.syncTaskPanel()
	ended := item.snap.Ended
	text, target, field, io := item.currentAnswer().pasteText(), item.target, item.field, a.textIO()
	a.async(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		res := deliver.Insert(ctx, io, deliver.Request{
			Text: text, Target: target, TargetOnly: true, TaskField: field, AnyEditable: true,
			Self: os.Getpid(), Activate: func(pid int) bool { ok, _ := activateTarget(pid); return ok },
			VerifyMS: deliver.DefaultVerifyMS,
		})
		a.post(func() {
			item.inserting = false
			switch {
			case res.Reason == deliver.ReasonNotFront && res.Focus.PID == target.PID:
				a.showNotice(sessionNotice{text: i18n.T("Return to the original field and selection, or copy the result.")})
			case res.Reason == deliver.ReasonNotFront:
				a.showNotice(sessionNotice{text: uitext.WhyInCard(res.Reason, false, target.Name)})
			case !res.Inserted:
				a.showNotice(sessionNotice{text: uitext.DeliveryText(res, target)})
			case !item.sending && !item.snap.State.Busy() && item.snap.Ended == ended:
				item.field = "" // The paste consumed the original selection.
				a.panelDrop(id)
			}
		})
	})
}

// Without a bound field the result can still be copied.
func (a *app) canInsertTask(item *taskItem) bool {
	return item.field != "" && item.target.PID != 0 && !isSelf(item.target) && taskGives(item.snap) && !item.reports()
}

// taskPostEvery is the least time between two changes of one task that
// reach the window: dsh sends up to 16 messages a second (8 at the median
// peak, dsh 0.2.3a3), and each change draws the whole window. A new
// state, a new request and the end go at once.
const taskPostEvery = 250 * time.Millisecond

// taskAfter is time.After; tests make the wait end when they say.
var taskAfter = time.After

// watchTask posts the changes of item's run to the window, the newest at
// most every taskPostEvery, until gone.
func (a *app) watchTask(item *taskItem, run taskRun, gone chan struct{}) {
	var last time.Time
	var shown harness.Snapshot
	for {
		select {
		case <-run.Changes():
		case <-gone:
			return
		}
		snap := run.Snapshot()
		if wait := taskPostEvery - time.Since(last); wait > 0 && snap.State == shown.State && snap.ID == shown.ID && len(snap.Asks) == len(shown.Asks) {
			select { // the rest of the wait, then the newest
			case <-taskAfter(wait):
			case <-gone:
				return
			}
			snap = run.Snapshot()
		}
		last, shown = time.Now(), snap
		a.post(func() {
			if item.gone == gone {
				a.taskChanged(item, snap)
			}
		})
	}
}

// taskChanged shows a task's new state. Once it rests, what it changed in
// its folder is counted and the task is kept.
func (a *app) taskChanged(item *taskItem, snap harness.Snapshot) {
	old := item.snap
	item.record(snap)
	if a.quitting {
		return
	}
	if !snap.Started.Equal(old.Started) || !snap.State.Busy() {
		item.permissions = taskPermissions{mode: settings.TaskMode(a.prefs.Features.TaskPermission)}
		item.pathChecks = nil
	} else if old.ID != "" && snap.ID != old.ID {
		// A replacement session must not restore a revoked preset mid-turn.
		item.permissions = taskPermissions{}
		item.pathChecks = nil
	}
	a.checkTaskPaths(item)
	a.panelChanged(item, old)
	if item.delegation != nil && old.State != snap.State {
		a.vocodeChanged(item)
	}
	if old.State != snap.State || len(old.Words) == 0 && len(snap.Words) > 0 {
		a.buildTrayMenu()
	}
	if snap.State.Busy() || !old.State.Busy() {
		if !item.private && taskProgressChanged(old, snap) {
			a.saveTasks()
		}
		return
	}
	a.prefetchTaskCover(item, snap)
	// What was typed and chosen for its requests goes with them.
	ofTask := func(key string) bool { return strings.HasPrefix(key, item.id+"/") }
	maps.DeleteFunc(a.tasksUI.typed, func(key string, _ *string) bool { return ofTask(key) })
	maps.DeleteFunc(a.tasksUI.choices, func(key string, _ map[string]string) bool { return ofTask(key) })
	a.taskFolderChanged(item) // tasks_files.go
	a.saveTasks()             // tasks_store.go
	a.checkTaskServices(item.id, nil)
	a.sleepTasks()
}

// Only one window owns the draft, even when a task opens above the list.
func (a *app) tasksWatched() bool {
	return isSelf(a.front) && a.shownPath() == tasksPath && !a.settingsOpen && !a.panel.overList()
}

func (a *app) stopTask(id string) {
	if item := a.task(id); item != nil && item.run != nil {
		if item.sending {
			item.sendStopped = true
		}
		item.permissions = taskPermissions{}
		item.run.Stop()
	}
}

// taskAnswers are the answers so far to the request ask of task id, by
// question: what was typed, or else the option that was chosen.
func (a *app) taskAnswers(id, ask string, questions []harness.Question) map[string]string {
	answers := map[string]string{}
	for _, q := range questions {
		if typed := a.tasksUI.typed[id+"/"+ask+"/"+q.ID]; typed != nil && strings.TrimSpace(*typed) != "" {
			answers[q.ID] = strings.TrimSpace(*typed)
		} else if label := a.tasksUI.choices[id+"/"+ask][q.ID]; label != "" {
			answers[q.ID] = label
		}
	}
	return answers
}

// taskQuestionsOf are the questions of the open request ask of task id.
func (a *app) taskQuestionsOf(id, ask string) (*taskItem, []harness.Question) {
	item := a.task(id)
	if item == nil {
		return nil, nil
	}
	i := slices.IndexFunc(item.snap.Asks, func(open harness.Ask) bool { return open.ID == ask })
	if i < 0 {
		return nil, nil
	}
	return item, item.snap.Asks[i].Questions
}

// chooseTaskOption takes label as the answer to question of the request
// ask of task id, in place of what was typed for it. A request of one
// question is answered by that click; one of several waits for Send
// answers, so that a slip of the hand sends nothing.
func (a *app) chooseTaskOption(id, ask, question, label string) {
	_, questions := a.taskQuestionsOf(id, ask)
	if len(questions) == 0 {
		return
	}
	key := id + "/" + ask
	if a.tasksUI.choices == nil {
		a.tasksUI.choices = map[string]map[string]string{}
	}
	if a.tasksUI.choices[key] == nil {
		a.tasksUI.choices[key] = map[string]string{}
	}
	a.tasksUI.choices[key][question] = label
	if typed := a.tasksUI.typed[key+"/"+question]; typed != nil {
		*typed = ""
	}
	if len(questions) == 1 {
		a.sendTaskAnswers(id, ask)
		return
	}
	a.panel.question = min(a.panel.question+1, len(questions)-1) // the number keys answer the next one
}

// sendTaskAnswers answers the request ask of task id with what was chosen
// and typed; a question without either goes unanswered. Nothing is sent
// with no answer at all: Skip the question is for that. The answers stay
// until the turn ends: a question comes back if they do not get through.
func (a *app) sendTaskAnswers(id, ask string) {
	item, questions := a.taskQuestionsOf(id, ask)
	answers := a.taskAnswers(id, ask, questions)
	if item == nil || len(answers) == 0 {
		return
	}
	if item.run == nil || item.run.Answer(ask, answers) != nil {
		return
	}
	a.panelAnswered()
}

// declineTask leaves a request unanswered: Harness takes the safe way.
func (a *app) declineTask(id, ask string) {
	item, questions := a.taskQuestionsOf(id, ask)
	if item == nil {
		return
	}
	if item.run == nil || item.run.Answer(ask, nil) != nil {
		return
	}
	a.forgetTaskAnswers(id+"/"+ask, questions)
	a.panelAnswered()
}

// forgetTaskAnswers drops what was chosen and typed for a request.
func (a *app) forgetTaskAnswers(key string, questions []harness.Question) {
	delete(a.tasksUI.choices, key)
	for _, q := range questions {
		delete(a.tasksUI.typed, key+"/"+q.ID)
	}
}

// removeTask deletes a task that does not work; its files stay.
func (a *app) removeTask(id string) {
	item := a.task(id)
	if item == nil || !item.atRest() {
		return
	}
	a.forgetTask(item)
	a.saveTasks()
}

// tasksAsking is how many tasks ask the user something.
func (a *app) tasksAsking() int {
	n := 0
	for _, item := range a.tasks.items {
		if item.visibleSnapshot().State == harness.Asking {
			n++
		}
	}
	return n
}

// taskInput is what item's card is built from.
func (a *app) taskInput(item *taskItem, now time.Time) taskStateInput {
	choices := map[string]map[string]string{}
	for _, ask := range item.snap.Asks {
		choices[ask.ID] = a.taskAnswers(item.id, ask.ID, ask.Questions)
	}
	return taskStateInput{mailEdit: item.currentMail(), CustomModel: item.model.Provider != "", ID: item.id, HasDraft: item.waitingDraft != nil, Title: item.request(), Name: item.name, Dir: item.dir, Home: a.homeDir, Turns: item.turns, Snapshot: item.visibleSnapshot(), FollowedSteps: item.followedSteps, PathChecks: item.pathChecks, NoDiff: item.noDiff, Files: item.files, FinderOnly: item.finderOnly, Undo: item.undo, Services: item.services, Choices: choices, CanInsert: a.canInsertTask(item), Sends: a.sgliveSends != nil && a.sgliveSends(item.run), Paused: a.taskPaused(item), NoRepeat: a.sgliveNoRepeat(item), Reports: item.reports(), Now: now}
}

func (a *app) tasksPageModel(now time.Time) tasksViewState {
	a.tasksLookAgain(now)
	translator := i18n.CurrentTranslator()
	f := a.prefs.Features
	input := tasksViewStateInput{
		PermissionHint: !f.TaskComputer || !a.computerSetup.Access,
		Query:          a.tasksUI.query, Limit: a.tasksUI.shown, Sent: a.tasksUI.sent, InPanel: a.panel.overList(),
		Missing: a.tasks.missing, NoKey: a.tasks.noKey, Told: f.TaskTold, SGLive: a.tasks.sglive, Setup: a.tasks.setup,
		Sending: a.tasks.sending, Problem: a.tasks.problem, Now: now,
		Dir: a.draftDir(), Home: a.homeDir, Ask: settings.TaskMode(f.TaskPermission) == settings.TaskAutomatic, Keys: f.Task.Keys, Trigger: f.Task.Trigger, Problems: uitext.HotkeyProblemsFor(translator, f, hotkey.Task)[0],
		Draft: a.tasksUI.draft, To: a.tasks.to, NewDraft: a.tasks.newDraft != nil, Selection: a.tasks.selection,
	}
	a.taskModelInput(&input)
	if input.To != "" && a.task(input.To) == nil {
		input.To = "" // Keep the draft visible until its card exists.
	}
	for _, item := range a.tasks.items {
		input.Items = append(input.Items, a.taskInput(item, now))
	}
	state := buildTasksViewState(translator, input)
	if input.To == "" && !input.SGLive {
		state.Inputs = a.taskInputsView()
		state.Ready = state.Ready && !state.Inputs.Blocked
	}
	return state
}

// closeTasks saves the last known state before closing each process.
// A process that outlasts tasksQuit loses its stdin when Voxt exits.
func (a *app) closeTasks() {
	// A newer snapshot may still be queued for the window.
	for _, item := range a.tasks.items {
		if item.run != nil && item.snap.State.Busy() {
			item.record(item.run.Snapshot())
		}
	}
	save := a.savingTasks()
	var ending sync.WaitGroup
	if setup := a.tasks.setup; setup.cancel != nil {
		setup.cancel()
		if setup.finished != nil {
			ending.Go(func() { <-setup.finished })
		}
	}
	for _, item := range a.tasks.items {
		if item.private || !a.prefs.Privacy.KeepHistory {
			ending.Go(a.forgetting(item))
		} else if item.run != nil {
			ending.Go(item.run.Close)
		}
	}
	ending.Go(a.tasks.forgets.Wait)
	if a.tasks.warm != nil {
		ending.Go(a.tasks.warm.Close)
	}
	ended := make(chan struct{})
	go func() { ending.Wait(); close(ended) }()
	select {
	case <-ended:
	case <-time.After(tasksQuit):
	}
	save()
}

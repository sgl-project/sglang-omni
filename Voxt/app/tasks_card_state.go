package main

// What a task's card shows, on the Tasks page and in the task panel alike
// (tasks_card_view.go draws it): how the task is in one line, how far it
// is in three, what it needs, and its answer in two parts. A card is one
// conversation with Harness: when a turn is over it waits for the user,
// who says the next thing in the same session; nothing is ever "done".

import (
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// The tones of a task: how it is, as a mark and a colour (toneMark).
const (
	toneWork = "work" // it works
	toneNeed = "need" // it asks the user something
	toneWait = "wait" // its turn is over: the user may say the next thing
	toneStop = "stop" // the user stopped it
	toneFail = "fail"
)

func (task *taskViewState) displayTitle() string {
	if task.Name != "" {
		return task.Name
	}
	return task.Title
}

type taskViewState struct {
	Name      string `json:"name,omitempty"`
	report    string
	documents map[string]bool
	videos    map[string]string
	HasDraft  bool   `json:"has_draft,omitempty"`
	ID        string `json:"id"`
	// Title is what the user asked first; Turns are the earlier turns,
	// and Words what they said in this one (not the title again).
	Title string              `json:"title"`
	Turns []taskTurnViewState `json:"turns"`
	Words []string            `json:"words"`
	// Status ("Working", "Result ready") is in Tone; Time is how long
	// the turn took, or takes.
	Status  string `json:"status"`
	Hint    string `json:"hint,omitempty"`  // when a paused task goes on
	Sends   bool   `json:"sends,omitempty"` // a screenshot is on its way to a model
	Loads   bool   `json:"loads,omitempty"` // Status says that a model is loading
	Tone    string `json:"tone"`
	Time    string `json:"time"`
	Running bool   `json:"running"`
	// How far a task that works is: StepOf ("Step 2 of 4") with Fraction
	// of its plan done, Now the item of the plan it is on, Step its last
	// step in words with that step's own StepTime, and Progress what it
	// said last.
	denied    bool    // the current status is a refusal
	planIndex int     // One-based, zero when the task has no current plan item.
	StepOf    string  `json:"step_of"`
	Fraction  float32 `json:"fraction"`
	Now       string  `json:"now"`
	Step      string  `json:"step"`
	StepTime  string  `json:"step_time"`
	Progress  string  `json:"progress"`
	// Details are its plan and every step, under DetailsLine.
	Todos       []harness.Todo     `json:"todos"`
	Details     []string           `json:"details"`
	DetailsLine string             `json:"details_line"`
	Asks        []taskAskViewState `json:"asks"`
	taskAnswerViewState
	// Note is why it stopped when the user did not stop it; Problem why
	// it failed, with its fix.
	Note        string            `json:"note"`
	Problem     *taskFixViewState `json:"problem"`
	CanContinue bool              `json:"can_continue"` // go on from where it stopped, at once
	CanInsert   bool              `json:"can_insert"`   // there is an app its answer goes back into
	Reports     bool              `json:"reports"`      // the answer only says what it did to files: to go on comes first
	// Files changed in this turn and services that still run.
	Undo           []undoFileViewState `json:"undo,omitempty"`
	UndoMessage    string              `json:"undoMessage,omitempty"`
	SavedFile      string              `json:"savedFile,omitempty"`
	HasVersions    bool                `json:"hasVersions,omitempty"`
	finderOnly     map[string]bool
	Files          []foldersnap.Change    `json:"files"`
	Services       []taskServiceViewState `json:"services"`
	StoppingPID    int                    `json:"stopping_pid"`
	ServiceProblem string                 `json:"service_problem"`
	// Open: it shows whole on the page; else as a row of its day, with
	// Line (the first line of its answer) and Clock (when its turn ended).
	Open  bool   `json:"open"`
	Line  string `json:"line"`
	Clock string `json:"clock"`
}

type taskServiceViewState struct {
	url    string
	Name   string          `json:"name"`
	PID    int             `json:"pid"`
	target harness.Service // Keep the process identity for Stop, not just its PID.
}

// taskTurnViewState is an earlier turn: what the user said and the answer.
type taskTurnViewState struct {
	Words []string `json:"words"`
	taskAnswerViewState
}

type taskStateInput struct {
	mailEdit             *taskMailEdit
	CustomModel          bool
	HasDraft             bool
	ID, Title, Dir, Home string
	Name                 string
	Turns                []taskTurn
	Snapshot             harness.Snapshot
	FollowedSteps        int
	NoDiff               bool
	CanInsert            bool // there is an app to put the answer in
	Sends                bool // a screenshot is on its way to a model (tasks_sglive.go)
	Loads                bool // its request waits for a model that is still loading (tasks_sglive_loading.go)
	Paused               bool // it waits while the user speaks or writes (tasks_sglive.go)
	NoRepeat             bool // its words must not go out again by themselves (tasks_sglive_screen.go)
	Reports              bool // the answer only says what it did to files
	FinderOnly           map[string]bool
	images               *taskImageSet
	Files                []foldersnap.Change
	Undo                 taskUndo
	Services             *taskServices
	// Choices are the answers chosen so far, by request and question.
	PathChecks map[string]*taskPathCheck
	Choices    map[string]map[string]string
	Now        time.Time
}

func buildTaskViewState(translator *i18n.Translator, in taskStateInput) taskViewState {
	s, end := in.Snapshot, in.Snapshot.Ended
	if s.State.Busy() {
		end = in.Now
	}
	task := taskViewState{ID: in.ID, HasDraft: in.HasDraft, Title: in.Title, Name: in.Name, Words: s.Words, Running: s.State.Busy(), Sends: in.Sends, Time: clock(max(end.Sub(s.Started), 0)),
		CanInsert: in.CanInsert && taskGives(s), Reports: in.Reports}
	task.Status, task.Tone = taskStatus(translator, s)
	for i, turn := range in.Turns {
		if i == 0 && len(turn.Words) > 0 {
			turn.Words = turn.Words[1:] // the title says them
		}
		view := taskTurnViewState{Words: turn.Words, taskAnswerViewState: taskAnswer(turn.Result)}
		view.developer(turn.Result, "", "")
		if len(view.Words) > 0 || view.taskAnswerViewState != (taskAnswerViewState{}) {
			task.Turns = append(task.Turns, view)
		}
	}
	if len(in.Turns) == 0 && len(s.Words) > 0 {
		task.Words = s.Words[1:]
	}
	switch {
	case taskGives(s):
		task.taskAnswerViewState = taskAnswerWithVideo(s)
		task.developer(s.Result, in.ID, in.Dir)
		if r := task.Result; r != nil && r.Mail != nil && in.ID != "" {
			e := taskMailEdit{id: in.ID, source: s.Result, turn: s.Started, draft: *r.Mail}
			if in.mailEdit != nil {
				e = *in.mailEdit
			}
			r.edit = &e
			r.Mail = &e.draft
			task.CanInsert = task.CanInsert && strings.TrimSpace(e.draft.Body) != ""
		}
		if in.NoDiff && len(in.Files) == 0 {
			task.Status = translator.T("Model reply")
		}
	case s.State == harness.Stopped || s.State == taskInterrupted:
		task.Lead = taskText(s.Result) // where it got to
		switch s.Reason {
		case harness.ReasonBudget:
			task.Note = translator.T("Stopped after 25 replies without usage data. Resume to continue.")
		case harness.ReasonRepeated:
			task.Note = translator.T("Stopped after repeated attempts made no progress. Check the last step before continuing.")
		case harness.ReasonRefused:
			task.Note = translator.T("Stopped because you refused three steps. Say what to do instead.")
		}
	}
	if s.State == harness.Stopped && s.StoppedProcesses {
		task.Note = strings.TrimSpace(task.Note + " " + translator.T("Background processes started this turn also stopped."))
	}
	if s.State == taskInterrupted {
		if s.ID == "" {
			task.Note = translator.T("No session was saved. Check what ran before starting a new task.")
		} else {
			task.Note = translator.T("Voxt closed before receiving the result. Check your files and running processes before continuing.")
		}
	}
	if s.State == harness.Failed {
		task.Problem = taskFailure(translator, s, in.CustomModel)
	}
	// After a failure that the user solves elsewhere (a key, the balance)
	// too: its own button only leads there.
	task.CanContinue = s.State == harness.Stopped || s.State == taskInterrupted && s.ID != "" ||
		task.Problem != nil && task.Problem.Action != taskFixContinue
	if (s.State == harness.Failed || s.State == harness.Stopped || s.State == taskInterrupted) && s.NeedsReview() {
		in.NoRepeat = true
		task.Note = strings.TrimSpace(task.Note + " " + translator.T("Check what already happened and give new instructions to avoid submitting twice."))
	}
	if in.NoRepeat {
		task.CanContinue = false
		if task.Problem != nil && task.Problem.Action == taskFixContinue {
			task.Problem.Button, task.Problem.Action = "", ""
		}
	}
	for _, ask := range s.Asks {
		task.Asks = append(task.Asks, buildTaskAsk(translator, ask, in))
	}
	addTaskProgress(translator, &task, in)
	if in.Loads && s.State == harness.Working && !in.Paused {
		task.Status, task.Loads = translator.T("Loading the model"), true
	}
	if in.Paused {
		task.Status, task.Hint = translator.T("Paused"), translator.T("It goes on after you send your words, or stop editing them.")
	}
	if !task.Running {
		task.report = developerReport(translator, in)
		task.Files = in.Files
		task.videos = taskLocalPaths(in.Dir, in.Home, in.Files)
		for path := range task.videos {
			if !in.images.allows(path) {
				delete(task.videos, path)
				continue
			}
			if taskDocumentPreview(path) {
				if task.documents == nil {
					task.documents = map[string]bool{}
				}
				task.documents[path] = true
			}
		}
		task.finderOnly = in.FinderOnly
		task.Undo, task.UndoMessage, task.SavedFile = in.Undo.files, in.Undo.message, in.Undo.saved
		task.HasVersions = s.HasVersions
		if services := in.Services; services != nil {
			task.StoppingPID, task.ServiceProblem = services.stopping, services.problem
			for _, service := range services.list {
				task.Services = append(task.Services, taskServiceViewState{
					url: services.urls[service.PID], Name: plainText(oneLine(service.Name)), PID: service.PID, target: service,
				})
			}
		}
	}
	return task
}

// taskGives reports whether s has an answer to insert or copy: its turn
// is over by itself. One that was stopped only says where it got to.
func taskGives(s harness.Snapshot) bool { return s.State == harness.Waiting && s.Result != "" }

// taskStatus is how a task is, in a word or two, and its tone: the card,
// its row, its tab and the capsule all say it with these.
func taskStatus(translator *i18n.Translator, s harness.Snapshot) (text, tone string) {
	switch s.State {
	case harness.Working:
		return translator.T("Working"), toneWork
	case harness.Asking:
		if len(s.Asks) > 0 && len(s.Asks[0].Questions) == 0 {
			return translator.T("Needs your OK"), toneNeed
		}
		return translator.T("Needs your answer"), toneNeed
	case harness.Stopping:
		return translator.T("Stopping…"), toneStop
	case taskInterrupted:
		return translator.T("Result unconfirmed"), toneStop
	case harness.Stopped:
		return translator.T("Stopped"), toneStop
	case harness.Failed:
		return translator.T("Failed"), toneFail
	}
	if s.Result == "" {
		return translator.T("No final reply"), toneWait
	}
	return translator.T("Result ready"), toneWait
}

// addTaskProgress gives task its three lines and Details.
func addTaskProgress(translator *i18n.Translator, task *taskViewState, in taskStateInput) {
	s := in.Snapshot
	current := -1
	for i, todo := range s.Todos {
		task.Todos = append(task.Todos, harness.Todo{Text: plainText(todo.Text), Status: todo.Status})
		if todo.Status == "completed" {
			continue
		}
		if current < 0 || todo.Status == "in_progress" && s.Todos[current].Status != "in_progress" {
			current = i // the one it is on, else the first that waits
		}
	}
	if task.Running && current >= 0 {
		task.Fraction = float32(s.CompletedTodos()) / float32(len(s.Todos))
		task.planIndex = current + 1
		task.StepOf = translator.T("Step %d of %d", task.planIndex, len(s.Todos))
		task.Now = task.Todos[current].Text
	}
	if n := len(s.Steps); n > 0 && task.Running {
		last := s.Steps[n-1]
		task.Step = taskStepWords(translator, last, in.Dir, in.Home)
		reads := 0
		for i := n - 1; i >= 0 && (s.Steps[i].Tool == "read" || s.Steps[i].Tool == "read_image"); i-- {
			reads++
		}
		if reads > 1 { // a run of them is one line
			task.Step = translator.N(reads, "Read %d file", "Read %d files", reads)
		}
		if !last.Started.IsZero() && !last.Done && !last.Failed {
			task.StepTime = clock(max(in.Now.Sub(last.Started), 0)) // it counts on while a long command says nothing
		}
	}
	switch n := len(s.Said); {
	case task.Running && s.Retrying && in.CustomModel:
		task.Progress = translator.T("The model is not responding. Trying again…")
	case task.Running && s.Retrying:
		task.Progress = translator.T("DeepSeek does not answer. Trying again…") // said now, not when it gives up
	case task.Running && n > 0:
		task.Progress = taskText(s.Said[n-1].Text)
	case task.Running && len(s.Steps) == 0 && len(s.Todos) == 0 && len(s.Asks) == 0:
		// The first seconds have no step and no word yet (3 to 7 s, dsh
		// 0.2.3a3): the card is never an empty box.
		task.Progress = translator.T("Working out how to do it…")
	}
	if s.Background > 0 {
		task.Progress = translator.N(s.Background, "%d command still runs.", "%d commands still run.", s.Background)
	}
	var previous harness.Step
	retry, last := 0, 0
	for i, step := range s.Steps {
		file := step.Tool == "write" || step.Tool == "edit"
		if file && (previous.Failed || previous.Denied) && previous.Tool == step.Tool &&
			previous.Detail == step.Detail && previous.Input == step.Input && previous.ID != "" && step.ID != "" {
			if step.ID == previous.ID && (step.Failed || step.Denied) {
				// A repeated failure for one call is not another attempt.
				if previous.Denied || !step.Denied {
					continue
				}
				task.Details = task.Details[:len(task.Details)-1]
			} else if step.ID != previous.ID {
				retry++
			}
		} else {
			retry = 0
		}
		previous, last = step, i+1
		var text string
		if step.Tool == "bash" {
			if d := oneLine(stepArgs(step).Description); d != "" {
				text = d
			} else {
				text = translator.T("Shell command")
			}
		} else {
			text = taskStepText(translator, step, in.Dir, in.Home)
		}
		if step.Denied {
			if file {
				text = homeShort(step.Detail, in.Home)
			}
			text = translator.T("Denied: %s", text)
		} else if file && step.Failed {
			text = translator.T("Could not write %s", homeShort(step.Detail, in.Home))
		} else if step.Failed {
			text = translator.T("Step failed: %s", text)
		}
		if retry > 0 {
			text = translator.T("Retry %d · %s", retry, text)
		}
		task.Details = append(task.Details, plainText(text))
	}
	if s.State == harness.Working && previous.Denied {
		// A follow-up leaves the refused call in Details, not in the headline.
		if last > in.FollowedSteps {
			task.denied = true
			task.Status = translator.T("Denied")
			if previous.Tool == "write" || previous.Tool == "edit" {
				task.Status = translator.T("Denied · file not written")
			}
		}
		task.StepOf, task.Now, task.Step, task.StepTime, task.Progress = "", "", "", "", ""
		task.planIndex, task.Fraction = 0, 0
	} else if s.State == harness.Working && (previous.Tool == "write" || previous.Tool == "edit") && (previous.Failed || retry > 0) {
		task.Step = task.Details[len(task.Details)-1]
	}
	if !task.Running && !taskGives(s) {
		if n := len(task.Details); n > 0 {
			task.Step = translator.T("Last step · %s", task.Details[n-1])
		}
		if n := len(s.Said); n > 0 && s.Result == "" {
			task.Progress = translator.T("Last update · %s", taskText(s.Said[n-1].Text))
		}
	}
	if len(task.Details) == 0 && len(task.Todos) == 0 && s.TurnTokens == 0 {
		return
	}
	parts := []string{translator.T("Details")}
	if n := len(task.Details); n > 0 {
		parts = append(parts, translator.N(n, "%d step", "%d steps", n))
	}
	if len(s.Steps) > 0 && !task.Running {
		parts = append(parts, task.Time)
	}
	if s.TurnTokens > 0 {
		parts = append(parts, translator.T("%s tokens this turn", taskCount(s.TurnTokens)))
		task.Details = append(task.Details, translator.T("This turn: %d tokens", s.TurnTokens))
		if s.TurnAgentTokens > 0 {
			task.Details = append(task.Details, translator.T("Included from subagents: %d tokens", s.TurnAgentTokens))
		}
	}
	if s.Tokens > 0 {
		task.Details = append(task.Details, translator.T("Conversation total: %d tokens", s.Tokens))
	}
	task.DetailsLine = strings.Join(parts, " · ")
}

// taskFailure is why a task failed, in words, with the one button that
// helps: what solves it, or the same words sent again.
func taskFailure(translator *i18n.Translator, s harness.Snapshot, custom bool) *taskFixViewState {
	if problem := taskDesktopProblem(translator, s.Err); problem != nil {
		return problem
	}
	fix := func(text, button, action string) *taskFixViewState {
		return &taskFixViewState{Text: text, Button: button, Action: action, Warn: true, Progress: -1}
	}
	again := func(text string) *taskFixViewState { return fix(text, translator.T("Try again"), taskFixContinue) }
	if custom {
		switch s.Reason {
		case harness.ReasonKey, harness.ReasonBalance:
			return fix(translator.T("Check the selected model’s API key and account balance."), translator.T("Language models"), taskFixService)
		case harness.ReasonNetwork, harness.ReasonBusy:
			return again(translator.T("Could not reach the selected model. Check the service and try again."))
		}
	}
	switch s.Reason {
	case harness.ReasonPath:
		return fix(translator.T("Voxt blocked this change because the file path was unclear. Ask the task to use the full path without . or .. components."), "", "")
	case reasonSGLiveAway, reasonSGLiveOld, reasonSGLiveInUse, reasonSGLiveModel, reasonSGLiveScreen, reasonSGLiveUnseen, reasonSGLiveMoved, reasonSGLivePrompt, reasonSGLiveError:
		problem := again(sgliveProblem(translator, s.Reason))
		if s.Err != nil {
			problem.Detail = s.Err.Error()
		}
		return problem
	case harness.ReasonVersion:
		return again(translator.T("Voxt could not save the original file. This edit was blocked."))
	case harness.ReasonFollowUp:
		return fix(translator.T("Voxt could not confirm whether the task received your follow-up."), "", "")
	case harness.ReasonStop:
		return fix(translator.T("Voxt could not confirm that all background processes stopped."), "", "")
	case harness.ReasonBackup:
		return again(translator.T("Could not back up the task folder. Check the backup limits in Settings › Vocode. The request was not sent."))
	case harness.ReasonInstall:
		return fix(i18n.PlatformFor(translator, "DeepSeek Harness is not on this Mac yet.", "DeepSeek Harness is not installed on this PC yet."), translator.T("Install"), taskFixSetup)
	case harness.ReasonKey:
		return fix(translator.T("DeepSeek did not accept the API key."), translator.T("Check the key"), taskFixKey)
	case harness.ReasonBalance:
		return fix(translator.T("The DeepSeek account has no balance left."), translator.T("Top up"), taskFixTopUp)
	case harness.ReasonNetwork:
		return again(translator.T("Could not reach DeepSeek. Check the network."))
	case harness.ReasonBusy:
		return again(translator.T("DeepSeek had a problem. Try again in a minute."))
	case harness.ReasonLength:
		return fix(translator.T("The answer got too long and was cut off."), translator.T("Continue"), taskFixContinue)
	}
	why := ""
	if s.Err != nil {
		why = s.Err.Error()
	}
	lower := strings.ToLower(why)
	switch {
	case custom && (strings.Contains(lower, "does not support tools") || strings.Contains(lower, "does not support tool call") ||
		strings.Contains(lower, "tools are not supported") || strings.Contains(lower, "tool calling is not supported") ||
		strings.Contains(lower, "tool calls are not supported")):
		return fix(translator.T("This model doesn’t support tool calls. Start a new task with another model."), translator.T("Task model"), taskFixModel)
	case strings.Contains(lower, "no space left") || strings.Contains(lower, "enospc"):
		return fix(translator.T("The disk is full."), translator.T("Free up space"), taskFixStorage)
	case strings.Contains(lower, "fork/exec") || strings.Contains(lower, "exec format error") || strings.Contains(lower, "bad cpu type"):
		return taskDesktopProblem(translator, harness.ErrDesktopInvalid)
	}
	problem := again(translator.T("DeepSeek Harness stopped with an error. What it did is kept."))
	problem.Detail = why
	return problem
}

// taskRowLine is what a task's row says after what was asked: the first
// line of its answer, or else how it is.
func taskRowLine(task taskViewState) string {
	if task.Problem != nil {
		return task.Problem.Text
	}
	if task.Tone == toneStop && task.Note != "" && task.Lead == "" {
		return task.Note
	}
	line, _, _ := strings.Cut(strings.TrimSpace(task.Lead+"\n"+task.Give), "\n")
	switch line = strings.TrimLeft(line, "#*>`- "); {
	case line == "":
		return task.Status
	case task.Tone == toneStop:
		return i18n.T("%s. %s", task.Status, line)
	}
	return line
}

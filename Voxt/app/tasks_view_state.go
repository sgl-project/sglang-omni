package main

// What the Tasks page shows (tasks_page.go): the draft with what goes
// along and what keeps it from going, the settings in a line, and the
// tasks: those at work whole, the others by day.

import (
	"slices"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

// tasksBatch is the number of history rows per page.
const tasksBatch = 20

type tasksViewState struct {
	PermissionHint bool                `json:"permission_hint,omitempty"`
	KeyNotice      *keyNoticeViewState `json:"key_notice,omitempty"`
	taskDraftViewState
	ModelHint  string                      `json:"model_hint,omitempty"`
	ModelLabel string                      `json:"model_label,omitempty"`
	Models     []settingsLanguageViewState `json:"models,omitempty"`
	// Examples show on a page without tasks.
	Examples []string `json:"examples"`
	// Settings says them in one line; KeyProblems are the shortcut's.
	Settings    string   `json:"settings"`
	KeyProblems []string `json:"key_problems"`
	// Hint is how to speak a task; NoKeys: no shortcut does, and the line
	// offers one.
	Hint   string `json:"hint"`
	NoKeys bool   `json:"no_keys"`
	// Tasks are those at work and the one the draft is for, Days the
	// others. Ticking: refresh progress or recheck free space.
	Tasks   []taskViewState    `json:"tasks"`
	Days    []taskDayViewState `json:"days"`
	Ticking bool               `json:"ticking"`
	// Total is how many tasks there are, Shown how many of Days may show,
	// More the offer of older ones, and NoMatch what an empty search says.
	InPanel bool   `json:"-"`
	Total   int    `json:"total"`
	Shown   int    `json:"shown"`
	More    string `json:"more"`
	NoMatch string `json:"no_match"`
}

// taskDraftViewState is the draft, as the page and the panel show it.
type taskDraftViewState struct {
	Inputs         taskInputView   `json:"-"`
	ReturnFinishes bool            `json:"-"`
	CanStop        bool            `json:"-"`
	NewDraft       bool            `json:"new_draft,omitempty"`
	Elapsed        string          `json:"-"`
	LiveText       string          `json:"-"`
	Voice          *cardVoiceState `json:"-"`
	Recognizing    bool            `json:"-"`
	Folder         string          `json:"folder,omitempty"`
	To             string          `json:"to"` // the task it goes to, "" for a new one
	// Selection tells of the selected text that goes along, with its ×;
	// SelectionCut that it is only the beginning.
	Selection    string `json:"selection"`
	SelectionCut string `json:"selection_cut"`
	// Blocks are what keeps it from going, each with its fix, and Problem
	// why the last Send did not go.
	Blocks  []taskFixViewState `json:"blocks"`
	Problem *taskFixViewState  `json:"problem"`
	Sending bool               `json:"sending"`
	Ready   bool               `json:"ready"`
}

// taskDayViewState is a day of tasks: "Today", "Yesterday"…
type taskDayViewState struct {
	Title string          `json:"title"`
	Tasks []taskViewState `json:"tasks"`
}

type tasksViewStateInput struct {
	PermissionHint bool
	ModelLabel     string
	Model, Address string
	ModelProblem   *taskFixViewState
	Models         []settingsLanguageViewState
	// What keeps a draft from going, and the download of DeepSeek Harness.
	Missing, NoKey, Told, Sending bool
	SGLive                        bool // tasks go to an SGLive gateway
	Setup                         taskSetup
	Problem                       *taskFixViewState // why the last Send did not go
	Dir, Home, Keys, Trigger      string
	Ask                           bool
	Problems                      []string // of the shortcut
	// The draft, the task it is for, and the selected text that goes along.
	Draft, To string
	NewDraft  bool
	Selection taskSelection
	// Query is the search, Limit how many tasks of Days show (0:
	// tasksBatch). Sent tracks tasks sent on this visit.
	Query   string
	Limit   int
	Sent    map[string]bool
	InPanel bool
	Now     time.Time
	Items   []taskStateInput
}

func buildTasksViewState(translator *i18n.Translator, in tasksViewStateInput) tasksViewState {
	state := tasksViewState{
		PermissionHint:     in.PermissionHint,
		taskDraftViewState: buildTaskDraft(translator, in),
		InPanel:            in.InPanel, KeyProblems: in.Problems, NoKeys: in.Keys == "",
		Ticking: in.Setup.busy || in.Setup.err == errSetupDisk, Total: len(in.Items), Shown: max(in.Limit, tasksBatch),
	}
	folder := homeShort(in.Dir, in.Home)
	if in.To != "" {
		state.Settings = translator.T("New tasks: %s", folder)
	} else {
		state.Settings = translator.T("Task folder: %s", folder)
	}
	if in.Keys != "" {
		speak := uitext.HotkeyTextFor(translator, in.Keys)
		if in.To == "" && !in.InPanel && len(in.Problems) == 0 {
			switch in.Trigger {
			case settings.TriggerLong:
				state.Hint = translator.T("Hold %s while speaking and release to stop, or type here.", speak)
			case settings.TriggerDouble:
				if taskStopsWithSingleTap(in.Keys) {
					state.Hint = translator.T("Press %s twice to speak and once to stop, or type here.", speak)
				} else {
					state.Hint = translator.T("Press %s twice to speak and twice again to stop, or type here.", speak)
				}
			default:
				state.Hint = translator.T("Press %s in any app and speak, or type here.", speak)
			}
		} else {
			state.Settings = translator.T("Speak with %s. %s", speak, state.Settings)
		}
	}
	if len(in.Models) > 0 && (!in.NoKey || in.Model != "") {
		state.ModelLabel, state.Models = in.ModelLabel, in.Models
		state.ModelHint = taskModelHint(translator)
	} else if in.Model != "" {
		state.Settings = translator.T("%s, %s", state.Settings, in.Model+" ("+in.Address+")")
	}
	if state.Total == 0 {
		for _, example := range taskExampleList(translator) {
			state.Examples = append(state.Examples, example.Text)
		}
	}
	query, shown, older := strings.TrimSpace(in.Query), 0, 0
	matched := false
	for _, item := range in.Items {
		s := item.Snapshot
		if item.ID == in.To && in.To != "" {
			state.Folder = translator.T("Task folder: %s", homeShort(item.Dir, in.Home))
			if s.State == harness.Stopping {
				state.Ready = false
			}
		}
		matches := query == "" || taskMatches(item, query)
		matched = matched || matches
		if s.State.Busy() || item.ID == in.To || item.HasDraft { // Pin pending work and drafts under any filter.
			task := buildTaskViewState(translator, item)
			task.Open = !in.InPanel && (item.ID == in.To || len(s.Asks) > 0)
			task.HasDraft = item.HasDraft || item.ID == in.To && in.Draft != ""
			task.Line = taskRowLine(task)
			state.Tasks, state.Ticking = append(state.Tasks, task), state.Ticking || task.Running
			continue
		}
		switch { // only the tasks that show are built: of 300 kept, 20 at first
		case !matches && !in.Sent[item.ID]:
			continue
		case shown == state.Shown:
			older++
			continue
		}
		shown++
		task := buildTaskViewState(translator, item)
		task.Line, task.Clock = taskRowLine(task), taskClock(translator, s.Ended, in.Now)
		title := meetingGroup(translator, s.Ended, in.Now) // meetings_view_state.go: the same days
		if n := len(state.Days); n == 0 || state.Days[n-1].Title != title {
			state.Days = append(state.Days, taskDayViewState{Title: title})
		}
		day := &state.Days[len(state.Days)-1]
		day.Tasks = append(day.Tasks, task)
	}
	if older > 0 {
		state.More = translator.N(older, "Show %d older task", "Show %d older tasks", older)
	}
	if query != "" && !matched && shown == 0 {
		state.NoMatch = translator.T("Nothing found for “%s”.", noteExcerpt(query))
	}
	return state
}

// buildTaskDraft is the draft with what goes along and what is in its way.
func buildTaskDraft(translator *i18n.Translator, in tasksViewStateInput) taskDraftViewState {
	state := taskDraftViewState{NewDraft: in.NewDraft, To: in.To, Blocks: taskBlocks(translator, in), Problem: in.Problem, Sending: in.Sending}
	state.Ready = len(state.Blocks) == 0 && !in.Sending && strings.TrimSpace(in.Draft) != ""
	if excerpt := noteExcerpt(oneLine(plainText(in.Selection.Text))); excerpt != "" {
		state.Selection = translator.T("With the selected text: “%s”", excerpt)
		if in.Selection.App != "" {
			state.Selection = translator.T("With the text selected in %s: “%s”", plainText(in.Selection.App), excerpt)
		}
		if in.Selection.Cut {
			state.SelectionCut = translator.T("Too long: only its first %d characters go along.", taskSelectionRunes)
		}
	}
	return state
}

// taskMatches reports whether the name, requests or replies match the query.
func taskMatches(item taskStateInput, query string) bool {
	texts := append([]string{item.Name, item.Snapshot.Result}, item.Snapshot.Words...)
	for _, turn := range item.Turns {
		texts = append(append(texts, turn.Words...), turn.Result)
	}
	return slices.ContainsFunc(texts, func(text string) bool { return len(findFolded(text, query)) > 0 })
}

// taskClock is when a task's turn was over, as its day group needs it: the
// time on its own today and yesterday, whose group names the day; else
// with the day.
func taskClock(translator *i18n.Translator, at, now time.Time) string {
	y, m, d := now.Date()
	if !at.Before(time.Date(y, m, d-1, 0, 0, 0, 0, now.Location())) {
		return at.In(now.Location()).Format("15:04")
	}
	return translator.DateTimeAt(at, now)
}

// While recording, both helpers fire modifier-only double taps on the
// first release. Keys and mouse buttons still require two presses.
func taskStopsWithSingleTap(keys string) bool {
	chord, err := hotkey.Parse(keys)
	return err == nil && chord.ModifierOnly()
}

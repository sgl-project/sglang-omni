package main

// What the task panel shows (tasks_panel_view.go draws it): the draft,
// one task's card, or the capsule that sums the tasks up.

import (
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

type taskPanelTab struct {
	ID      string `json:"id"`
	Text    string `json:"text"`
	Tone    string `json:"tone"`
	Current bool   `json:"current"`
}

// taskPanelCapsule is the folded panel: one line for all its tasks.
type taskPanelCapsule struct {
	Text     string  `json:"text"`
	Hint     string  `json:"hint"` // the key that acts on it: the task shortcut, r
	Tone     string  `json:"tone"`
	Fraction float32 `json:"fraction"` // of the plan done, for the ring

}

type taskPanelViewState struct {
	Width, Height int
	Sessions      []sessionChipViewState `json:"sessions,omitempty"`
	Open          bool                   `json:"open"`
	Focused       bool                   `json:"focused"`
	Ticking       bool                   `json:"ticking"` // a time shows that moves every second
	Capsule       taskPanelCapsule       `json:"capsule"`
	Tabs          []taskPanelTab         `json:"tabs"`
	Draft         taskDraftViewState     `json:"draft"`
	Drafting      bool                   `json:"drafting"` // the draft shows, for Draft.To
	// Card is the task the card shows; nil: the draft of a new one.
	Card     *taskViewState `json:"card"`
	Question int            `json:"question"` // the question the number keys answer
}

type taskPanelInput struct {
	Open, Drafting, Focused bool
	Current                 string
	Draft                   taskDraftViewState
	Tasks                   []taskViewState // the panel's, in tab order
	Question                int
	Shortcut                string // the task shortcut, as it reads
}

func buildTaskPanelViewState(translator *i18n.Translator, in taskPanelInput) taskPanelViewState {
	state := taskPanelViewState{Open: in.Open, Focused: in.Focused, Drafting: in.Drafting, Draft: in.Draft, Question: in.Question, Capsule: sumCapsule(translator, in)}
	if !in.Drafting {
		state.Draft.To = ""
	}
	for i := range in.Tasks {
		task := &in.Tasks[i]
		state.Ticking = state.Ticking || task.Running
		if task.ID == in.Current {
			state.Card = task
			if state.Draft.Voice != nil && !task.HasDraft && len(task.Asks) == 0 {
				state.Draft.To = task.ID
				state.Draft.CanStop = task.Running && task.Tone != toneStop
			}
		}
		if len(in.Tasks) > 1 || in.Current == "" {
			state.Tabs = append(state.Tabs, taskPanelTab{ID: task.ID, Text: noteExcerpt(task.Title), Tone: task.Tone, Current: task.ID == in.Current})
		}
	}
	return state
}

// The capsule describes the task that a click will reopen.
func sumCapsule(translator *i18n.Translator, in taskPanelInput) taskPanelCapsule {
	if len(in.Tasks) == 0 {
		return taskPanelCapsule{}
	}
	first, n, same := in.Tasks[0], len(in.Tasks), 0
	for _, task := range in.Tasks {
		if task.ID == in.Current {
			first = task
			break
		}
	}
	for _, task := range in.Tasks {
		if task.Tone == first.Tone {
			same++
		}
	}
	capsule := taskPanelCapsule{Text: first.Status, Tone: first.Tone}
	switch {
	case first.Tone == toneNeed:
		capsule.Hint = in.Shortcut
		if n > 1 {
			capsule.Text = translator.N(same, "%d tasks · %d needs you", "%d tasks · %d need you", n, same)
		}
	case first.Tone == toneFail && n > 1:
		capsule.Text = translator.T("%d tasks · %d failed", n, same)
	case first.Running:
		capsule.Fraction = first.Fraction
		if n > 1 {
			capsule.Text = translator.T("%d tasks", n)
			capsule.Fraction = 0
		} else if first.Tone == toneWork {
			// Leave room for the count and time even with a long action.
			switch {
			case first.planIndex > 0:
				capsule.Text = cutTitle(oneLine(first.Now), 21) + " " + itoa(first.planIndex) + "/" + itoa(len(first.Todos))
			case first.Step != "":
				capsule.Text = cutTitle(oneLine(first.Step), 24)
			case first.Title != "":
				capsule.Text = cutTitle(oneLine(plainText(first.Title)), 24)
			}
		}
		capsule.Text += " · " + first.Time
	case n > 1:
		capsule.Text = translator.T("%d tasks", n)
	}
	return capsule
}

// taskPanelModel is what the panel shows now.
func (a *app) taskPanelModel(now time.Time) taskPanelViewState {
	translator := i18n.CurrentTranslator()
	in := taskPanelInput{
		Open: a.panel.open, Drafting: a.panel.draft, Focused: a.panel.keyed, Current: a.panel.current,
		Draft: a.tasksPageModel(now).taskDraftViewState, Question: a.panel.question,
	}
	if keys := a.prefs.Features.Task.Keys; keys != "" {
		in.Shortcut = uitext.HotkeyTextFor(translator, keys)
	}
	editor := in.Drafting && in.Draft.To == in.Current
	direct := !in.Drafting && in.Current != "" && a.tasksUI.draft == ""
	if editor || direct {
		live := a.taskVoiceOnCard()
		voice := a.cardVoice(live && a.sess.State == session.Recording)
		voice.CanSpeak = !a.sess.State.Live() && !in.Draft.Sending
		voice.SpeakKeys = in.Shortcut
		in.Draft.Voice = &voice
		in.Draft.ReturnFinishes = voice.Recording && a.returnFinishes()
		in.Draft.Recognizing = live && !voice.Recording
		in.Draft.Ready = in.Draft.Ready && !live
		if live && !a.prefs.Overlay.HideLiveText {
			in.Draft.LiveText = a.sess.Partial
		}
	}
	for _, item := range a.panelTasks() {
		in.Tasks = append(in.Tasks, buildTaskViewState(translator, a.taskInput(item, now)))
	}
	state := buildTaskPanelViewState(translator, in)
	if in.Open {
		if in.Draft.Voice != nil && in.Draft.Voice.Recording && !a.sess.StartedAt.IsZero() {
			state.Ticking = true
			state.Draft.Elapsed = clock(max(now.Sub(a.sess.StartedAt), 0))
		}
		state.Draft.Folder = ""
		if in.Current == "" {
			state.Draft.Folder = homeShort(a.tasksDir(), a.homeDir)
		} else if item := a.task(in.Current); item != nil && item.dir != "" && item.dir != a.tasksDir() {
			state.Draft.Folder = translator.T("Task folder: %s", homeShort(item.dir, a.homeDir))
		}
		state.Width, state.Height = a.panelFace()
		state.Sessions = a.taskSessionChips(true)
	}
	return state
}

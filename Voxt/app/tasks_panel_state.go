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
	Fraction float32 `json:"fraction"`        // of the plan done, for the ring
	Sends    bool    `json:"sends,omitempty"` // a screenshot is on its way to a model
}

type taskPanelViewState struct {
	Quick         bool   `json:"-"`
	SingleTitle   string `json:"single_title,omitempty"`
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
	KeptDraft               bool
	UnreadResults           int
}

func buildTaskPanelViewState(translator *i18n.Translator, in taskPanelInput) taskPanelViewState {
	state := taskPanelViewState{Open: in.Open, Focused: in.Focused, Drafting: in.Drafting, Draft: in.Draft, Question: in.Question, Capsule: sumCapsule(translator, in)}
	if !in.Drafting {
		state.Draft.To = ""
	}
	for i := range in.Tasks {
		task := &in.Tasks[i]
		state.Ticking = state.Ticking || task.Running
		state.Capsule.Sends = state.Capsule.Sends || task.Sends
		if task.ID == in.Current {
			state.Card = task
			if len(in.Tasks) == 1 {
				state.SingleTitle = noteExcerpt(task.displayTitle())
			}
			if state.Draft.Voice != nil && !task.HasDraft && len(task.Asks) == 0 {
				state.Draft.To = task.ID
				state.Draft.CanStop = task.Running && task.Tone != toneStop
			}
		}
		if len(in.Tasks) > 1 || in.Current == "" || in.Draft.NewDraft {
			state.Tabs = append(state.Tabs, taskPanelTab{ID: task.ID, Text: noteExcerpt(task.displayTitle()), Tone: task.Tone, Current: task.ID == in.Current})
		}
	}
	if in.Current != "" && in.Draft.NewDraft {
		state.Tabs = append(state.Tabs, taskPanelTab{Text: translator.T("New task")})
	}
	return state
}

// The capsule describes the task that a click will reopen.
func sumCapsule(translator *i18n.Translator, in taskPanelInput) taskPanelCapsule {
	if len(in.Tasks) == 0 {
		return taskPanelCapsule{}
	}
	first := in.Tasks[0]
	for _, task := range in.Tasks {
		if task.ID == in.Current {
			first = task
			break
		}
	}
	title := cutTitle(oneLine(plainText(first.displayTitle())), 18)
	if in.KeptDraft {
		label := translator.T("Draft")
		if in.Current != "" && title != "" {
			label = title + " · " + label
		}
		return taskPanelCapsule{Text: label, Tone: toneWait}
	}
	capsule := taskPanelCapsule{Text: first.Status, Tone: first.Tone, Fraction: first.Fraction}
	if first.denied {
		capsule.Text = translator.T("Denied")
		if title != "" {
			capsule.Text = title + " · " + capsule.Text
		}
		return capsule
	}
	if first.Tone == toneNeed {
		capsule.Hint = in.Shortcut
	}
	if n := len(in.Tasks); n > 1 {
		// Keep the count for tasks without a title.
		if title == "" {
			same := 0
			for _, task := range in.Tasks {
				if task.Tone == first.Tone {
					same++
				}
			}
			switch first.Tone {
			case toneNeed:
				capsule.Text = translator.N(same, "%d tasks · %d needs you", "%d tasks · %d need you", n, same)
			case toneFail:
				capsule.Text = translator.T("%d tasks · %d failed", n, same)
			default:
				capsule.Text = translator.T("%d tasks", n)
			}
			return capsule
		}
		if first.Tone == toneWait {
			capsule.Text = translator.T("Done")
			if in.UnreadResults > 1 {
				capsule.Hint = "+" + itoa(in.UnreadResults-1)
			}
		} else if first.Tone == toneWork && first.planIndex > 0 {
			capsule.Text = itoa(first.planIndex) + "/" + itoa(len(first.Todos))
		}
		capsule.Text = title + " · " + capsule.Text
		return capsule
	}
	if first.Running && first.Tone != toneNeed {
		if first.Tone == toneWork {
			// Leave room for the count and time even with a long action.
			switch {
			case first.planIndex > 0:
				capsule.Text = cutTitle(oneLine(first.Now), 21) + " " + itoa(first.planIndex) + "/" + itoa(len(first.Todos))
			case first.Step != "":
				capsule.Text = cutTitle(oneLine(first.Step), 24)
			case first.displayTitle() != "":
				capsule.Text = cutTitle(oneLine(plainText(first.displayTitle())), 24)
			}
		}
		capsule.Text += " · " + first.Time
	}
	return capsule
}

// taskPanelModel is what the panel shows now.
func (a *app) taskPanelModel(now time.Time) taskPanelViewState {
	translator := i18n.CurrentTranslator()
	in := taskPanelInput{
		Open: a.panel.open, Drafting: a.panel.draft, Focused: a.panel.keyed, Current: a.panel.current,
		Draft: a.tasksPageModel(now).taskDraftViewState, Question: a.panel.question,
		KeptDraft: !a.panel.open && a.hasTaskDraft(),
	}
	if keys := a.prefs.Features.Task.Keys; keys != "" {
		in.Shortcut = uitext.HotkeyTextFor(translator, keys)
	}
	editor := in.Drafting && in.Draft.To == in.Current
	direct := !in.Drafting && in.Current != "" && !a.hasTaskDraft()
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
		task := buildTaskViewState(translator, a.taskInput(item, now))
		in.Tasks = append(in.Tasks, task)
		if item.unseen && task.Tone == toneWait {
			in.UnreadResults++
		}
	}
	state := buildTaskPanelViewState(translator, in)
	if in.Open {
		if in.Draft.Voice != nil && in.Draft.Voice.Recording && !a.sess.StartedAt.IsZero() {
			state.Ticking = true
			state.Draft.Elapsed = clock(max(now.Sub(a.sess.StartedAt), 0))
		}
		state.Draft.Folder = ""
		if in.Current == "" {
			state.Draft.Folder = homeShort(a.draftDir(), a.homeDir)
		} else if item := a.task(in.Current); item != nil && item.dir != "" && item.dir != a.tasksDir() {
			state.Draft.Folder = translator.T("Task folder: %s", homeShort(item.dir, a.homeDir))
		}
		state.Width, state.Height = a.panelFace()
		state.Quick = a.quickTaskPreview()
		if !state.Quick {
			state.Sessions = a.taskSessionChips(true)
		}
	}
	return state
}

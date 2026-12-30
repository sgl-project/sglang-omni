package main

import (
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// The card's dot.
const (
	meetingDotLive    = "live"
	meetingDotProblem = "problem"
	meetingDotOff     = "off"
)

// The card's shapes, which tell its modes apart.
const (
	meetingShapeChat  = "chat"  // Meeting: who said what; also every question
	meetingShapeStrip = "strip" // Subtitles: two lines, wide and dark
	meetingShapeMemo  = "memo"  // Voice memo: the time and a waveform
	meetingShapePill  = "pill"  // folded: the time and the mode's icon
)

// The questions the card asks in place of its text.
const (
	meetingAskQuiet   = "quiet"   // nobody spoke for meetingQuietAsk
	meetingAskKeep    = "keep"    // hardly anything was heard, or history is off
	meetingAskDiscard = "discard" // everything so far goes
)

type meetingModeOptionState struct {
	ID       string `json:"id"`
	Title    string `json:"title"`
	Hint     string `json:"hint,omitempty"`
	Selected bool   `json:"selected"`
}

// meetingMoreOptionState is an item of ⋯; Rule draws a line over it.
type meetingMoreOptionState struct {
	Checked bool   `json:"checked,omitempty"`
	ID      string `json:"id"`
	Label   string `json:"label"`
	Danger  bool   `json:"danger,omitempty"`
	Rule    bool   `json:"rule,omitempty"`
}

// meetingProblemViewState is what is wrong with the recording: Text over the
// transcript, Short in the row of a card that hides it.
type meetingProblemViewState struct {
	Key    string `json:"key"`
	Text   string `json:"text"`
	Short  string `json:"short"`
	Action string `json:"action,omitempty"` // Allow…, or Retry for a failed mode or Resume
	// ActionKind selects which existing card action the button runs. ActionID
	// is the mode to retry, when ActionKind is meetingProblemActionMode.
	ActionKind string `json:"action_kind,omitempty"`
	ActionID   string `json:"action_id,omitempty"`
}

type meetingQuestionViewState struct {
	ID     string `json:"id"`
	Title  string `json:"title"`
	Detail string `json:"detail"`
	No     string `json:"no"`
	Yes    string `json:"yes"`
	Danger bool   `json:"danger,omitempty"`
}

// meetingOverlayViewState is the meeting card: a row (dot, time, controls)
// and one thing under it, a question, a line that waits (Note), the
// captions, or the last lines said. Folded and as a voice memo, the row alone.
type meetingOverlayViewState struct {
	Visible bool   `json:"visible"`
	Shape   string `json:"shape"`
	// AtEdge: the card is where the captions are, at the middle of the
	// screen's bottom or top (CaptionsTop) edge.
	AtEdge      bool   `json:"at_edge,omitempty"`
	CaptionsTop bool   `json:"captions_top,omitempty"`
	ID          string `json:"id"`
	State       string `json:"state"`
	Mode        string `json:"mode"`
	Dot         string `json:"dot"`
	ElapsedText string `json:"elapsed_text"`
	Collapsed   bool   `json:"collapsed"` // folded
	Starting    bool   `json:"starting"`
	Paused      bool   `json:"paused"`
	// Controls: the mode, the language, Pause, End and ⋯, seen under the pointer.
	Controls    bool                     `json:"controls"`
	TimeStays   bool                     `json:"time_stays"`
	ModeTitle   string                   `json:"mode_title"`
	Modes       []meetingModeOptionState `json:"modes"`
	Translates  bool                     `json:"translates"`   // the language can be picked
	TargetTitle string                   `json:"target_title"` // "": lines are not translated
	Targets     []meetingModeOptionState `json:"targets"`
	MoreItems   []meetingMoreOptionState `json:"more_items"`

	Problem          *meetingProblemViewState      `json:"problem,omitempty"`
	Question         *meetingQuestionViewState     `json:"question,omitempty"`
	Note             string                        `json:"note,omitempty"`
	Saved            bool                          `json:"saved,omitempty"`
	CanKeepRecording bool                          `json:"can_keep_recording,omitempty"` // saved, but it can still go on
	OnlyTranslation  bool                          `json:"only_translation,omitempty"`
	NoSpeakers       bool                          `json:"no_speakers,omitempty"` // only the microphone was heard: lines name nobody
	Rows             []meetingOverlayTranscriptRow `json:"rows"`                  // of captions, the newest pair; of a voice memo, seen under the pointer
	Levels           []float64                     `json:"levels,omitempty"`      // a voice memo's waveform, oldest first
	Font             string                        `json:"-"`                     // the reading font
	Scale            float64                       `json:"-"`                     // Appearance.Scale, for the body's text
	Size             settings.CardFrame            `json:"-"`                     // the open card's; H 0: as high as its lines
}

// resizes says whether the card has edges to drag: open, its lines or the
// wait for them on it.
func (s meetingOverlayViewState) resizes() bool {
	return s.Controls && s.Shape == meetingShapeChat
}

// meetingActionError is a failed mode change or Resume whose reason stays on
// the card until the user retries it or another meeting starts.
type meetingActionError struct {
	err    error
	mode   meeting.Mode // the mode a failed change was heading for
	resume bool
}

// Card actions offered for meetingActionError. Empty keeps the card's existing
// system-audio permission action.
const (
	meetingProblemActionMode      = "mode"
	meetingProblemActionResume    = "resume"
	meetingProblemActionReprocess = "reprocess"
)

// meetingCardInput is what the card shows a meeting with, besides its snapshot.
type meetingCardInput struct {
	App       string // the call's app, "" when Voxt knows none
	Collapsed bool
	// ActionError is a mode change or Resume that did not happen. It takes the
	// card's problem slot; it is not a transient toast.
	ActionError *meetingActionError
	// CaptionsTop and OnlyTranslation are the settings' for Subtitles.
	CaptionsTop, OnlyTranslation bool
	Question                     string
	// After: the meeting ended, and its card says where it went. Saved: its summary is written, or none is.
	After, Saved bool
	// Now supplies the current time for the final pass's remaining-time estimate.
	Now     time.Time
	Stopped bool // it can still go on (meetingStop)
	Font    string
	// AutoTarget is the language Automatic translates into now.
	AutoTarget string
	Size       settings.CardFrame
	Scale      float64 // Appearance.Scale; zero is the usual size
}

// meetingTargetAuto is the language list's Automatic.
const meetingTargetAuto = "auto"

// meetingCardLines is how many of the last lines the card shows, but for one
// the user made higher: it has as many as fit.
const meetingCardLines = 3

// meetingTextScale is Appearance.Scale for the meeting's body; fixtures and
// the settings default leave it at zero for the usual size.
func meetingTextScale(scale float64) float32 {
	if scale <= 0 {
		return 1
	}
	return float32(scale)
}

// meetingMemoLines is how many a voice memo shows under the pointer.
const meetingMemoLines = 2

func buildMeetingOverlayViewState(translator *i18n.Translator, snapshot meeting.Snapshot, input meetingCardInput) meetingOverlayViewState {
	live := snapshot.State == meeting.StateRecording || snapshot.State == meeting.StatePaused
	starting, paused := snapshot.State == meeting.StateStarting, snapshot.State == meeting.StatePaused
	captions, memo := snapshot.Mode == meeting.ModeCaptions || snapshot.Presenting, snapshot.Mode == meeting.ModeRecording
	folded := input.Collapsed && !memo // a voice memo is small already
	state := meetingOverlayViewState{
		Visible: snapshot.State.Active() || input.After, ID: snapshot.ID, State: string(snapshot.State), Mode: string(snapshot.Mode),
		Shape: meetingShapeChat, AtEdge: captions && !folded, CaptionsTop: input.CaptionsTop && captions, OnlyTranslation: input.OnlyTranslation && captions,
		Dot: meetingDotOff, ElapsedText: formatMeetingOverlayElapsed(snapshot.Elapsed),
		Collapsed: folded, Starting: starting, Paused: paused, Font: input.Font, Size: input.Size, Scale: float64(meetingTextScale(input.Scale)),
		ModeTitle: meetingOverlayModeTitle(translator, snapshot.Mode),
	}
	if live || starting {
		state.Question = meetingCardQuestion(translator, input.Question)
	} else if snapshot.State == meeting.StateAsking {
		state.Question = meetingCardQuestion(translator, meetingAskKeep)
		if !snapshot.Mistake {
			state.Question.Detail = translator.T("Voxt is set not to keep a history")
		}
	}
	if state.Question != nil {
		state.TimeStays = true
		if live && !paused {
			state.Dot = meetingDotLive // it records until the answer
		}
		return state
	}
	if input.Stopped {
		state.TimeStays, state.Collapsed, state.Saved, state.CanKeepRecording = true, false, true, true
		return state
	}
	if !live && !starting {
		state.TimeStays, state.Collapsed, state.Saved = true, false, input.Saved
		if !input.Saved {
			state.Note = meetingFinishingNote(translator, snapshot, input.Now)
		}
		if input.After && snapshot.State == meeting.StateInterrupted {
			state.Saved = false
			state.Note = ""
			state.Problem = &meetingProblemViewState{
				Key: "meeting.finalize.failed", Text: translator.T("The meeting was not fully organized. Continue processing to finish it."),
				Short: translator.T("This meeting didn’t finish"), Action: translator.T("Continue processing"),
				ActionKind: meetingProblemActionReprocess, ActionID: snapshot.ID,
			}
			state.Dot = meetingDotProblem
		}
		return state
	}

	switch {
	case memo:
		state.Shape = meetingShapeMemo
	case folded:
		state.Shape = meetingShapePill
	case captions:
		state.Shape = meetingShapeStrip
	}
	row := memo || folded // the row alone
	state.Controls, state.TimeStays = true, row || paused
	if !paused {
		state.Dot = meetingDotLive
	}
	state.Problem = meetingCardProblem(translator, snapshot, input.App)
	if actionProblem := meetingCardActionProblem(translator, input.ActionError); actionProblem != nil {
		state.Problem = actionProblem
	}
	if state.Problem != nil {
		state.Dot = meetingDotProblem
	}
	for _, mode := range []meeting.Mode{meeting.ModeMeeting, meeting.ModeCaptions, meeting.ModeRecording} {
		state.Modes = append(state.Modes, meetingModeOptionState{
			ID: string(mode), Title: meetingOverlayModeTitle(translator, mode), Hint: meetingOverlayModeHint(translator, mode), Selected: snapshot.Mode == mode,
		})
	}
	state.Translates = live && !row && (snapshot.Mode == meeting.ModeMeeting || captions)
	if snapshot.Translate != "" {
		state.TargetTitle = compose.LanguageName(snapshot.Translate, translator.Locale())
	}
	state.Targets = append(state.Targets, meetingModeOptionState{Title: translator.T("Don’t translate"), Selected: snapshot.Translate == ""},
		meetingModeOptionState{ID: meetingTargetAuto, Title: translator.T("Automatic (now: %s)", compose.LanguageName(input.AutoTarget, translator.Locale())), Selected: snapshot.Translate != "" && snapshot.AutomaticTarget})
	for _, code := range compose.TargetLanguages {
		state.Targets = append(state.Targets, meetingModeOptionState{ID: code, Title: compose.LanguageName(code, translator.Locale()), Selected: code == snapshot.Translate && !snapshot.AutomaticTarget})
	}
	if state.Shape == meetingShapeStrip && state.TargetTitle != "" {
		state.MoreItems = append(state.MoreItems, meetingMoreOptionState{ID: "only-translation", Label: translator.T("Only show the translation"), Checked: input.OnlyTranslation})
	}
	if state.Shape == meetingShapeStrip {
		move := translator.T("Move to the top")
		if state.CaptionsTop {
			move = translator.T("Move to the bottom")
		}
		state.MoreItems = append(state.MoreItems, meetingMoreOptionState{ID: "move", Label: move})
	}
	if !folded && !memo {
		state.MoreItems = append(state.MoreItems, meetingMoreOptionState{ID: "fold", Label: translator.T("Fold into a pill")})
	}
	state.MoreItems = append(state.MoreItems,
		meetingMoreOptionState{ID: "copy", Label: translator.T("Copy transcript"), Rule: len(state.MoreItems) > 0},
		meetingMoreOptionState{ID: "context", Label: translator.T("Context for this meeting…"), Rule: true},
		meetingMoreOptionState{ID: "dictionary", Label: translator.T("Dictionary…")},
		meetingMoreOptionState{ID: "discard", Label: translator.T("Discard meeting…"), Danger: true, Rule: true},
	)
	if memo && !paused {
		state.Levels = snapshot.Levels[meeting.SourceMic]
	}
	if folded {
		return state
	}
	lines := meetingCardLines
	if memo {
		lines = meetingMemoLines
	} else if !captions && input.Size.H > 0 {
		lineH := meetingCardLineH * meetingTextScale(state.Scale)
		lines = max(lines, int(float32(input.Size.H-meetingCardRowH)/(lineH+meetingCardGap))+1)
	}
	state.NoSpeakers = memo || !captions && !meetingOverlayOthersSpoke(snapshot)
	state.Rows = meetingOverlayTranscriptRows(translator, snapshot)
	if snapshot.Presenting && input.OnlyTranslation {
		state.Rows = meetingCaptionRows(snapshot.Captions, true)
	}
	if n := len(state.Rows); n > lines {
		state.Rows = state.Rows[n-lines:]
	}
	if len(state.Rows) == 0 {
		state.Note = translator.T("Listening…")
		return state
	}
	state.Rows[0].First = true // the first line on the card names its speaker
	if state.NoSpeakers {
		for i := range state.Rows {
			state.Rows[i].Who = ""
		}
	}
	return state
}

// meetingFinishingNote names the actual post-meeting stage. A remaining-time
// estimate is useful only once enough of the final pass has completed to make
// the measured rate representative; otherwise no estimate is shown.
func meetingFinishingNote(translator *i18n.Translator, snapshot meeting.Snapshot, now time.Time) string {
	switch snapshot.Stage {
	case meeting.StageSaving:
		return translator.T("Saving the meeting")
	case meeting.StageSummary:
		return translator.T("Writing the summary")
	case meeting.StageTranscribing:
		progress := min(max(snapshot.Progress, 0), 1)
		note := translator.T("Transcribing the recording · %d%%", int(progress*100))
		if progress >= 0.2 && !snapshot.Since.IsZero() && now.After(snapshot.Since) {
			elapsed := now.Sub(snapshot.Since)
			remaining := time.Duration(float64(elapsed) * (1 - progress) / progress).Round(time.Second)
			if remaining >= time.Second {
				note += " · " + translator.T("about %s left", formatMeetingOverlayElapsed(remaining))
			}
		}
		return note
	default:
		if snapshot.State == meeting.StateFinishing {
			return translator.T("Finishing the meeting…")
		}
		return translator.T("Writing the summary")
	}
}

func meetingCardQuestion(translator *i18n.Translator, id string) *meetingQuestionViewState {
	keep := translator.T("Continue recording")
	switch id {
	case meetingAskQuiet:
		return &meetingQuestionViewState{ID: id, Title: translator.T("Meeting over?"), Detail: translator.T("Nobody has spoken for 5 minutes"), No: keep, Yes: translator.T("Stop and save")}
	case meetingAskKeep:
		return &meetingQuestionViewState{ID: id, Title: translator.T("Keep this meeting?"), Detail: translator.T("Only a few words were recorded"), No: translator.T("Discard"), Yes: translator.T("Keep")}
	case meetingAskDiscard:
		return &meetingQuestionViewState{ID: id, Title: translator.T("Discard this meeting?"), Detail: translator.T("Recording stops and everything so far is deleted"), No: keep, Yes: translator.T("Discard"), Danger: true}
	}
	return nil
}

func meetingCardActionProblem(translator *i18n.Translator, action *meetingActionError) *meetingProblemViewState {
	if action == nil || action.err == nil {
		return nil
	}
	problem := &meetingProblemViewState{
		Key:   "meeting.mode.failed",
		Text:  buildMeetingStartViewState(translator, action.err).Text,
		Short: translator.T("Recording problem"),
	}
	switch {
	case meetingStartAction(action.err) == actionPermissions:
		// Allow… opens System Settings; after the grant, the same menu or
		// Continue button retries the operation.
		problem.Action = translator.T("Allow…")
	case action.resume:
		problem.Key, problem.ActionKind = "meeting.resume.failed", meetingProblemActionResume
		problem.Action = translator.T("Retry")
	default:
		problem.ActionKind, problem.ActionID = meetingProblemActionMode, string(action.mode)
		problem.Action = translator.T("Retry")
	}
	return problem
}

func meetingCardProblem(translator *i18n.Translator, snapshot meeting.Snapshot, app string) *meetingProblemViewState {
	if snapshot.Problem == nil {
		if snapshot.CaptionMissed {
			return &meetingProblemViewState{Key: "caption_missed", Text: translator.T("A caption was skipped. Check the meeting language model and connection."), Short: translator.T("A caption was skipped")}
		}
		return nil
	}
	key := snapshot.Problem.Key
	problem := &meetingProblemViewState{Key: key, Text: meetingOverlayStateProblemText(translator, key), Short: translator.T("Recording problem")}
	if key == meeting.ProblemKeySystemSilent {
		problem.Action = translator.T("Allow…")
		if app == "" {
			problem.Text = translator.T("No sound from the other apps for 30 seconds. If others are talking, Voxt needs permission to hear them")
			problem.Short = translator.T("No sound from the other apps")
		} else {
			problem.Text = translator.T("No sound from %s for 30 seconds. If others are talking, Voxt needs permission to hear them", app)
			problem.Short = translator.T("No sound from %s", app)
		}
	}
	if problem.Text == "" {
		return nil
	}
	return problem
}

func meetingOverlayModeTitle(translator *i18n.Translator, mode meeting.Mode) string {
	switch mode {
	case meeting.ModeCaptions:
		return translator.T("Subtitles")
	case meeting.ModeSubtitles: // from before captions, only in the settings file
		return translator.T("System audio only")
	case meeting.ModeRecording:
		return translator.T("Voice memo")
	default:
		return translator.X("meeting mode", "Meeting")
	}
}

func meetingOverlayModeHint(translator *i18n.Translator, mode meeting.Mode) string {
	switch mode {
	case meeting.ModeCaptions:
		return translator.T("Captions for a talk, a video or your own slides")
	case meeting.ModeRecording:
		return translator.T("Thinking out loud, or a talk in the room")
	default:
		return translator.T("A call on Zoom, Meet or Teams")
	}
}

// meetingSavedFor is how long the card says where the meeting went.
const meetingSavedFor = 7 * time.Second

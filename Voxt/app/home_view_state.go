package main

import (
	"slices"
	"strings"
	"time"
	"unicode"

	"github.com/sgl-project/sglang-omni/Voxt/internal/activity"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/pages/home"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

type homeSloganViewState struct {
	Before string `json:"before"`
	Keys   string `json:"keys"`
	After  string `json:"after"`
}

type recentItem struct {
	id, kind, title, source string
	at                      time.Time
	length                  time.Duration // a meeting's
}

type recentViewState struct {
	ID   string `json:"id"`
	Kind string `json:"kind"`
	Text string `json:"text"`
	Meta string `json:"meta"`
}

type homeUsage struct {
	asrMS    int64
	asrCount int
	recent   [4]recentItem
	// count is how many results the history has, up to homeNewResults; used the features among them, with "dictionary" and "snippets" once they hold something.
	count int
	used  map[string]bool
}

type homeSidebarState struct {
	Hidden          []string `json:"hidden,omitempty"`
	Disabled        []string `json:"disabled,omitempty"`
	SGLiveAvailable bool     `json:"sglive_available,omitempty"`
	SGLiveOn        bool     `json:"sglive_on,omitempty"`
}

type homeViewState struct {
	Outfit      string                   `json:"outfit,omitempty"`
	Sidebar     homeSidebarState         `json:"sidebar,omitzero"`
	Recent      []recentViewState        `json:"recent,omitempty"`
	KeepHistory bool                     `json:"keep_history"`
	Error       string                   `json:"error,omitempty"`
	Slogan      homeSloganViewState      `json:"slogan"` // how to start Transcribe
	Missing     []homeReadinessViewState `json:"missing"`
	Ready       []homeReadinessViewState `json:"ready"`
	// Activity is the activity calendar once its log was read.
	Activity *homeActivityViewState `json:"activity,omitempty"`
	Loading  bool                   `json:"loading,omitempty"` // the history is still being read
	Models   []homeModelViewState   `json:"models"`
	// Steps are a new user's first things to try, StepsDone how many are done; nil once they know Voxt.
	Steps     []homeStepViewState `json:"steps,omitempty"`
	StepsDone string              `json:"steps_done,omitempty"`
	Next      *homeStepViewState  `json:"next,omitempty"` // one feature not tried yet
}

type homeViewStateInput struct {
	ActivityPage    int
	StatsRange      string
	SidebarHidden   []string
	SGLiveAvailable bool
	KeepHistory     bool
	Error           string
	Features        settings.Features
	Readiness       []homeReadinessViewState
	Now             time.Time
	Activity        activity.Log
	ActivityRead    bool
	Usage           homeUsage
	Loading         bool
	Language        homeModelViewState // the AI service, as its status reads
	OpenAtLogin     bool
	Hidden          []string // the suggestions the user hid
}

func buildHomeViewState(translator *i18n.Translator, input homeViewStateInput) homeViewState {
	missing, ready := homeMissing(input.Readiness)
	state := homeViewState{
		Outfit:      home.OutfitOn(input.Now),
		KeepHistory: input.KeepHistory, Error: input.Error,
		Slogan: buildHomeSloganViewState(translator, input.Features), Missing: missing, Ready: ready,
		Loading: input.Loading, Models: buildHomeModels(translator, input),
	}
	state.Sidebar = homeSidebarState{Hidden: input.SidebarHidden, SGLiveAvailable: input.SGLiveAvailable, SGLiveOn: input.SGLiveAvailable && input.Features.SGLive.On}
	for _, id := range []string{"notes", "meetings", "tasks"} {
		if input.Features.IsHidden(id) {
			state.Sidebar.Disabled = append(state.Sidebar.Disabled, id)
		}
	}
	if input.KeepHistory && input.Error == "" {
		for _, item := range input.Usage.recent {
			if item.id == "" || input.Features.IsHidden(item.kind) {
				continue
			}
			title := item.title
			if item.kind == "meetings" && title == "" {
				title = translator.T("Meeting at %s", item.at.Local().Format("15:04"))
			}
			state.Recent = append(state.Recent, recentViewState{ID: item.id, Kind: item.kind, Text: title, Meta: recentMeta(translator, item, input.Now)})
		}
	}
	if input.ActivityRead {
		activity := buildHomeActivityViewState(translator, input.Activity, input.ActivityPage, input.Now, input.Usage, input.StatsRange)
		state.Activity = &activity
	}
	if input.KeepHistory && input.Error == "" && !input.Loading && len(missing) == 0 {
		if input.Usage.count < homeNewResults {
			state.Steps, state.StepsDone = buildHomeSteps(translator, input)
		}
		if state.Steps == nil {
			state.Next = buildHomeNext(translator, input)
		}
	}
	return state
}

func homeMissing(list []homeReadinessViewState) (missing, ready []homeReadinessViewState) {
	for _, item := range list {
		if item.Key == "home-asr" || item.Key == "home-llm" {
			continue // the Models card says it
		}
		if item.OK && !item.Warn {
			ready = append(ready, item)
		} else {
			missing = append(missing, item)
		}
	}
	return missing, ready
}

func buildHomeSloganViewState(translator *i18n.Translator, features settings.Features) homeSloganViewState {
	var first *settings.Hotkey
	if hotkeys := hotkey.HotkeysOf(features, hotkey.Transcribe); len(hotkeys) > 0 {
		first = &hotkeys[0]
	}
	before, keys, after := sloganHintFor(translator, first)
	state := homeSloganViewState{Before: before, Keys: keys, After: after}
	return state
}

// homeNewResults is how many results a user has before Home stops showing the first steps.
const homeNewResults = 20

// homeModelViewState is one of the two models Home shows: what it does, its name, and how it is.
type homeModelViewState struct {
	ID     string `json:"id"`
	Role   string `json:"role"`
	Name   string `json:"name"`
	State  string `json:"state"`
	Status string `json:"status"` // success, warning or danger
	Action string `json:"action,omitempty"`
	Fix    string `json:"fix,omitempty"`
}

// homeStepViewState is a thing to try: a first step, or the next suggestion.
type homeStepViewState struct {
	ID     string `json:"id"`
	Title  string `json:"title"`
	Text   string `json:"text"`
	Action string `json:"action"`
	Done   bool   `json:"done,omitempty"`
}

func buildHomeModels(translator *i18n.Translator, input homeViewStateInput) []homeModelViewState {
	speech := homeModelViewState{ID: "home-asr", Role: translator.T("Hears your voice"), State: translator.T("Ready"), Status: "success"}
	language := input.Language
	language.ID, language.Role = "home-llm", translator.T("Polishes, translates and writes")
	for _, item := range input.Readiness {
		switch {
		case item.Key == "home-asr" && item.OK:
			speech.Name = item.Text
		case item.Key == "home-asr":
			speech.Name, speech.State, speech.Status = translator.T("No speech model yet"), translator.T("Every feature needs one"), "warning"
			speech.Action, speech.Fix = item.Action, item.Fix
		case item.Key == "home-llm" && item.OK:
			language.Name = item.Text
			if language.State == "" {
				language.State, language.Status = translator.T("Ready"), "success"
			}
		case item.Key == "home-llm":
			language.Name, language.State, language.Status = translator.T("No AI service yet"), translator.T("Translate and Rewrite need one"), "warning"
			language.Action, language.Fix = translator.T("Set up…"), item.Fix
		}
	}
	return []homeModelViewState{speech, language}
}

// recentMeta is the line under a recent item: "Transcribe in Slack, 2 minutes ago".
func recentMeta(translator *i18n.Translator, item recentItem, now time.Time) string {
	name, when := pageTitleFor(translator, "/"+item.kind), uitext.TimeAgoFor(translator, item.at, now)
	switch {
	case item.kind == "meetings" && item.length > 0:
		return translator.T("%s, %s", translator.T("Meeting"), meetingLengthText(translator, item.length))
	case item.kind == "meetings":
		return translator.T("%s, %s", translator.T("Meeting"), when)
	case item.kind == "notes" && item.source != "":
		return translator.T("Saved to Notes from %s, %s", item.source, when)
	case item.source != "":
		return translator.T("%s in %s, %s", name, item.source, when)
	}
	return translator.T("%s, %s", name, when)
}

// meetingLengthText is a length in whole minutes: "1 h 5 min".
func meetingLengthText(translator *i18n.Translator, length time.Duration) string {
	minutes := max(1, int(length.Round(time.Minute)/time.Minute))
	if minutes >= 60 {
		return translator.T("%d h %d min", minutes/60, minutes%60)
	}
	return translator.T("%d min", minutes)
}

// buildHomeSteps are the first steps, without those of hidden features; nil when all are done.
func buildHomeSteps(translator *i18n.Translator, input homeViewStateInput) (steps []homeStepViewState, doneText string) {
	aiReady := false
	for _, item := range input.Readiness {
		aiReady = aiReady || item.Key == "home-llm" && item.OK
	}
	done := 0
	for _, step := range []homeStepViewState{
		{ID: "ai", Title: translator.T("Set up AI polish"), Text: translator.T("Removes ums and repeats. Translate and Rewrite need it too"), Action: translator.T("Set up…"), Done: aiReady},
		{ID: settings.HideTranslate, Title: translator.T("Try Translate"), Text: translator.T("Speak, or select text, and get it in another language"), Action: translator.T("Try"), Done: input.Usage.used["translate"]},
		{ID: "dictionary", Title: translator.T("Add names you use"), Text: translator.T("So people, products and terms are typed right"), Action: translator.T("Open Dictionary"), Done: input.Usage.used["dictionary"]},
		{ID: "meetings", Title: translator.T("Record your next call"), Text: translator.T("A live transcript of both sides, then the summary"), Action: translator.T("Open Meetings"), Done: input.Usage.used["meetings"]},
		{ID: "login", Title: translator.T("Open Voxt at login"), Text: translator.T("So the shortcut always works"), Action: translator.T("Turn on"), Done: input.OpenAtLogin},
	} {
		if input.Features.IsHidden(step.ID) {
			continue
		}
		if step.Done {
			done++
		}
		steps = append(steps, step)
	}
	if done == len(steps) {
		return nil, ""
	}
	return steps, translator.T("%d of %d done", done, len(steps))
}

// buildHomeNext is the first feature not tried yet that is neither hidden nor turned down.
func buildHomeNext(translator *i18n.Translator, input homeViewStateInput) *homeStepViewState {
	for _, step := range []homeStepViewState{
		{ID: "meetings", Title: translator.T("Record your next call"), Text: translator.T("Both sides, a live transcript, then the summary"), Action: translator.T("Open Meetings")},
		{ID: "notes", Title: translator.T("Save a thought without leaving your app"), Text: translator.T("Press the notes shortcut and say it. Voxt keeps it here"), Action: translator.T("Open Notes")},
		{ID: "snippets", Title: translator.T("Say a short cue, get a long text"), Text: translator.T("Like your address or a scheduling link"), Action: translator.T("Open Snippets")},
	} {
		if !input.Usage.used[step.ID] && !input.Features.IsHidden(step.ID) && !slices.Contains(input.Hidden, step.ID) {
			return &step
		}
	}
	return nil
}

// sloganMark stands for the keys in a translated hint, which is cut
// around it to put a key cap there.
const sloganMark = "\x00"

// sloganHintFor is the slogan's second half, how to start Transcribe with
// its first shortcut (h, nil for none), cut around the keys: "Press ",
// "fn", " to start". keys is "" without a shortcut: then before is the
// whole hint.
func sloganHintFor(translator *i18n.Translator, h *settings.Hotkey) (before, keys, after string) {
	if h == nil {
		return translator.T("Add a shortcut to start"), "", ""
	}
	var hint string
	switch h.Trigger {
	case settings.TriggerDouble:
		hint = translator.T("Double-press %s to start", sloganMark)
	case settings.TriggerLong:
		hint = translator.T("Hold %s and speak", sloganMark)
	default:
		hint = translator.T("Press %s to start", sloganMark)
	}
	before, after, _ = strings.Cut(hint, sloganMark)
	return before, uitext.HotkeyTextFor(translator, h.Keys), after
}

// countChars counts the characters of s that are not spaces.
func countChars(s string) int {
	n := 0
	for _, r := range s {
		if !unicode.IsSpace(r) {
			n++
		}
	}
	return n
}

// groupDigits writes n with thousands separators: 12,345.
func groupDigits(n int) string {
	s := itoa(n)
	if n < 0 || len(s) <= 3 {
		return s
	}
	var b strings.Builder
	for i, r := range s {
		if i > 0 && (len(s)-i)%3 == 0 {
			b.WriteByte(',')
		}
		b.WriteRune(r)
	}
	return b.String()
}

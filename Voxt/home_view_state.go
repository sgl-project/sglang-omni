package main

import (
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

// The outfits by the names the view files use: a view imports no domain
// package (internal/archtest's TestViewFiles).
const (
	outfitChristmas = home.OutfitChristmas
	outfitNewYear   = home.OutfitNewYear
	outfitSpring    = home.OutfitSpring
)

type homeSloganViewState struct {
	Before string `json:"before"`
	Keys   string `json:"keys"`
	After  string `json:"after"`
	Model  string `json:"model,omitempty"`
}

type homeUsage struct {
	asrMS         int64
	asrCount      int
	lastProvider  string
	lastModel     string
	lastModelName string
}

type homeViewState struct {
	KeepHistory bool                     `json:"keep_history"`
	Error       string                   `json:"error,omitempty"`
	Slogan      homeSloganViewState      `json:"slogan"`
	Missing     []homeReadinessViewState `json:"missing"`
	Ready       []homeReadinessViewState `json:"ready"`
	// Activity is the activity calendar once its log was read.
	Activity *homeActivityViewState `json:"activity,omitempty"`
	// Insights is the log's totals above the calendar (insights_view.go).
	Insights *insightsViewState `json:"insights,omitempty"`
	// InsightsClosed folds Looking back to its title row.
	InsightsClosed bool `json:"insights_closed,omitempty"`
	// Outfit is what the mascot wears today (home.OutfitOn), "" none.
	Outfit string `json:"outfit,omitempty"`
}

type homeViewStateInput struct {
	KeepHistory  bool
	Error        string
	Features     settings.Features
	Readiness    []homeReadinessViewState
	Now          time.Time
	Activity     activity.Log
	ActivityRead bool
	ActivityPage int
	Usage        homeUsage
	// InsightsClosed is settings.Appearance.LookingBackClosed.
	InsightsClosed bool
}

func buildHomeViewState(translator *i18n.Translator, input homeViewStateInput) homeViewState {
	lastModelName := input.Usage.lastModelName
	if lastModelName == "" {
		lastModelName = uitext.ModelNameFor(translator, input.Usage.lastModel)
	}
	missing, ready := homeMissing(input.Readiness)
	state := homeViewState{
		KeepHistory: input.KeepHistory, Error: input.Error,
		Slogan: buildHomeSloganViewState(translator, input.Features, lastModelName), Missing: missing, Ready: ready,
		Outfit: home.OutfitOn(input.Now), InsightsClosed: input.InsightsClosed,
	}
	if input.ActivityRead {
		activity := buildHomeActivityViewState(translator, input.Activity, input.ActivityPage, input.Now, input.Usage)
		state.Activity = &activity
		insights := buildInsightsViewState(translator, input.Activity, input.Now)
		state.Insights = &insights
	}
	return state
}

func homeMissing(list []homeReadinessViewState) (missing, ready []homeReadinessViewState) {
	for _, item := range list {
		if item.OK {
			ready = append(ready, item)
		} else {
			missing = append(missing, item)
		}
	}
	return missing, ready
}

func buildHomeSloganViewState(translator *i18n.Translator, features settings.Features, lastModel string) homeSloganViewState {
	var first *settings.Hotkey
	if hotkeys := hotkey.HotkeysOf(features, hotkey.Transcribe); len(hotkeys) > 0 {
		first = &hotkeys[0]
	}
	before, keys, after := sloganHintFor(translator, first)
	state := homeSloganViewState{Before: before, Keys: keys, After: after}
	if lastModel != "" {
		state.Model = lastModel
	}
	return state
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

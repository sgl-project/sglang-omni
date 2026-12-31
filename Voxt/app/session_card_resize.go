package main

// The session window as a card (card.go): the answer card, or the recording
// bar with its live text in lines.

import (
	"slices"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// recordingSizeKey is the recording bar's size in Features.CardFrames.
const recordingSizeKey = "recording"

// voiceSizeKeys are the Features.CardFrames of Transcribe, Translate and
// Rewrite, which have one width together: Tab switches between them on the
// same bar. Files from before that may hold a width for each: the first wins.
// A feature whose size was picked in Settings (ownSize) keeps its own.
var voiceSizeKeys = []string{string(store.KindTranscribe), recordingSizeKey, string(store.KindTranslate), string(store.KindRewrite)}

func ownSize(f settings.Features, kind string) bool {
	_, picked := f.CardSizes[kind]
	return picked
}

// voiceWidth is the width the user dragged kind's bar and cards to: its own
// with a picked size, else the one they share; 0 for none.
func voiceWidth(f settings.Features, kind string) int {
	if ownSize(f, kind) {
		return f.CardFrames[kind].W
	}
	for _, key := range voiceSizeKeys {
		if w := f.CardFrames[key].W; w > 0 && !ownSize(f, key) {
			return w
		}
	}
	return 0
}

type answerCardWindow struct{ *app }

func (c answerCardWindow) resizing() *cardResize { return &c.ov.resize }
func (c answerCardWindow) face() (mygo.Rectangle, int, int) {
	return c.ov.frame, c.ov.w, c.ov.h
}
func (c answerCardWindow) minFace() (int, int) {
	if c.sizeKey() == recordingSizeKey {
		return layout.LinesMinW, linesMinH
	}
	return layout.AnswerW, layout.CardChrome + cardResizeBodyMin
}
func (c answerCardWindow) sizeKey() string {
	if mode := c.ov.projection.view.Mode; mode == ovRecording || mode == ovWorking {
		return recordingSizeKey
	}
	if card := c.ov.projection.view.Card; card != nil {
		return card.Kind
	}
	return ""
}
func (c answerCardWindow) placed(window mygo.Rectangle) {
	c.keepVoicePlace(window, c.ov.area, !c.voiceOpensDown(c.ov.area), false)
}
func (c answerCardWindow) sync() { c.overlaySync() }

// cardFrame is the size the user gave kind's card: the one being dragged
// to, or the saved one.
func (a *app) cardFrame(kind string) settings.CardFrame {
	if r := a.ov.resize; (r.wide || r.high) && r.key == kind {
		return a.ov.resize.frame
	}
	frame := a.prefs.Features.CardFrames[kind]
	if slices.Contains(voiceSizeKeys, kind) {
		frame.W = voiceWidth(a.prefs.Features, kind)
	}
	return frame
}

func (a *app) resizeCard(edges uint8, dx, dy float32) {
	a.resizeCardBy(answerCardWindow{a}, edges, dx, dy)
}

func (a *app) endCardResize() { a.endCardResizeOf(answerCardWindow{a}) }

// Keep the controls at the same screen coordinates when the session row
// switches between Rewrite and Tasks. A lone voice draft stays compact.
func (a *app) sharedSessionFace() bool {
	return a.prefs.Features.SessionsOn && a.prefs.Features.TasksOn && (a.box.open || a.answer.open || len(a.panel.ids) > 0 || len(a.slots) > 1)
}

func (a *app) sessionHeight(area mygo.Rectangle) int {
	h := a.prefs.Features.CardFrames["task"].H
	if h == 0 {
		h = boxFaceH
	}
	_, h = layout.FitFace(0, h, 0, a.sessionLeastHeight(), area, a.prefs.Overlay.Margin)
	return h
}

// sessionLeastHeight is the least height the cards joined by the session row need.
func (a *app) sessionLeastHeight() int {
	_, least := (taskCardWindow{a}).minFace()
	least = max(least, 360)
	for _, item := range a.panelTasks() {
		if len(item.snap.Asks) > 0 {
			ask := item.snap.Asks[0]
			if ask.Mail != nil || ask.Step.Tool == "send_mail" || ask.Step.Tool == "send_email" {
				least = max(least, 540)
			}
		}
	}
	return least
}

// Keep one width for the cards joined by the session row.
func (a *app) sessionWidth(area mygo.Rectangle) int {
	f := a.prefs.Features
	key := string(store.KindRewrite)
	w := voiceWidth(f, key)
	if task := f.CardFrames["task"].W; task > 0 && !ownSize(f, key) {
		w = task
	}
	if w == 0 {
		w = layout.CardSizes[f.CardSize(key)].Width(area, a.prefs.Overlay.Margin)
	}
	// Older task widths can be narrower than the answer card.
	return min(max(w, layout.AnswerW), layout.CardFillW(area, a.prefs.Overlay.Margin))
}

// A saved minimum is a resize limit, not permission to clip the face
// when moving to a smaller display. Shadows may extend past the edge.
func fitSessionFace(w, h int, area mygo.Rectangle) (int, int) {
	if area.Width > 0 && area.Height > 0 {
		return min(w, area.Width), min(h, area.Height)
	}
	return w, h
}

// New result cards inherit the session width. Keep explicit Translate
// and Transcribe sizes selected in Settings.
func (a *app) inheritSessionWidth(input *sessionCardProjectionInput, kind string) {
	if _, picked := a.prefs.Features.CardSizes[kind]; len(input.Sessions) > 0 && !picked && input.Frame.W == 0 {
		input.Frame.W = a.sessionWidth(a.ov.area)
	}
}

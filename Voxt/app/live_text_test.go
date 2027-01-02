package main

import (
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestLiveTextSwitch: Settings → Overlay style → Show live text off (Voxt
// 1.x's realtimeTextDisplayEnabled) leaves the words out of the pill, not
// a note the pill must show; another overlay setting changed keeps it.
func TestLiveTextSwitch(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/overlay")
	frames(tt)
	a.sess = session.Snapshot{ID: "s1", State: session.Recording, Partial: "so the meeting moves"}
	if text, _ := pillLineFor(i18n.CurrentTranslator(), a.pillSession(), time.Now()); text != "so the meeting moves" {
		t.Fatalf("on: %q", text)
	}
	scrollSettingsToText(tt, "Words as you speak")
	clickControl(t, tt, "Words as you speak")
	if o := a.settings.Get().Overlay; !o.HideLiveText {
		t.Fatalf("settings %+v", o)
	}
	if o := a.settings.Get().Overlay; !o.LiveLines {
		t.Errorf("off: the layout changed to %+v", o)
	}
	if text, _ := pillLineFor(i18n.CurrentTranslator(), a.pillSession(), time.Now()); text != "" {
		t.Errorf("off: %q", text)
	}
	a.pillNote.text, a.pillNote.id = "The sound could not be muted", "s1"
	if text, _ := pillLineFor(i18n.CurrentTranslator(), a.pillSession(), time.Now()); text != "The sound could not be muted" {
		t.Errorf("off, the note: %q", text)
	}
	a.pillNote.text, a.pillNote.id = "", ""
	clickControl(t, tt, "Words as you speak")
	if o := a.settings.Get().Overlay; o.HideLiveText || !o.LiveLines {
		t.Fatalf("enabled again: %+v", o)
	}
	for _, kind := range []store.Kind{store.KindTranscribe, store.KindTranslate} {
		a.sess.Kind = kind
		if text, _ := pillLineFor(i18n.CurrentTranslator(), a.pillSession(), time.Now()); text != "so the meeting moves" {
			t.Errorf("%s after enabling live text: %q", kind, text)
		}
	}
}

// TestLiveTextCardPreview: a follow-up's words in the answer card are
// drawn dim while they are the speech model's stream, and at full
// strength once the recognised text replaces them.
func TestLiveTextCardPreview(t *testing.T) {
	a, _, _ := newTestApp(t)
	for _, st := range cardSteps()[:9] { // to "follow-up-writing"
		st.apply(a)
		want, check := false, false
		switch st.name {
		case "follow-up-recording":
			want, check = true, true
		case "follow-up-writing":
			check = true
		}
		if !check {
			continue
		}
		card := a.cachedCard()
		found := false
		for index := 0; index < sessionCardBlockCount(&card); index++ {
			if block := sessionCardBlockAt(&card, index); block.User && block.Live && block.Text == "shorter" {
				found = true
				if block.Preview != want {
					t.Errorf("%s: preview %v, want %v", st.name, block.Preview, want)
				}
			}
		}
		if !found {
			t.Errorf("%s: no live follow-up in %+v", st.name, cardBubblesForTest(card))
		}
	}
}

// TestLiveTextCard: with Show live text off, a follow-up in the answer
// card shows neither the words being said nor the answer being written,
// as the pill does not.
// TestLiveTextNoLLMDraft: after stop, the pill keeps the live ASR text
// while the speech model finishes; while the language model works the
// stream's words become the text the model got, and never the model's
// draft (FB6). It went blank while the language model worked (#3644),
// then kept the stream's last partial, which can differ from what the
// model got. A file model's text never shows there (FB6). The stream's
// words are a preview, drawn dim; the text the model got is not.
func TestLiveTextNoLLMDraft(t *testing.T) {
	a, _, _ := newTestApp(t)
	stream, spoken := "meet at three tomorrow", "Meet at three tomorrow with VoxtNew"
	preview := func() bool {
		input := sessionOverlayProjectionInput{Snapshot: a.sess, Mode: ovRecording, PillNoteID: a.pillNote.id, PillNoteText: a.pillNote.text}
		return buildSessionPillViewState(i18n.CurrentTranslator(), input, time.Now()).LivePreview
	}
	a.sess = session.Snapshot{ID: "s1", State: session.Recording, Partial: stream}
	if text, _ := pillLineFor(i18n.CurrentTranslator(), a.pillSession(), time.Now()); text != stream || !preview() {
		t.Fatalf("recording: %q, preview %v", text, preview())
	}
	a.pillNote.id, a.pillNote.text = "s1", "Switched the microphone to AirPods. Recording continues."
	if preview() {
		t.Error("a note is drawn as a preview")
	}
	a.pillNote.id, a.pillNote.text = "", ""
	a.sess = session.Snapshot{State: session.Recognizing, Partial: stream}
	if text, _ := pillLineFor(i18n.CurrentTranslator(), a.pillSession(), time.Now()); text != stream || !preview() {
		t.Fatalf("recognizing: %q, preview %v", text, preview())
	}
	a.sess = session.Snapshot{State: session.Composing, Partial: stream, Spoken: spoken, Draft: "Meet at three."}
	if text, _ := pillLineFor(i18n.CurrentTranslator(), a.pillSession(), time.Now()); text != spoken || preview() {
		t.Fatalf("composing: %q, preview %v", text, preview())
	}
	a.sess = session.Snapshot{State: session.Composing, Spoken: spoken, Draft: "Meet at three."}
	if text, _ := pillLineFor(i18n.CurrentTranslator(), a.pillSession(), time.Now()); text != "" {
		t.Errorf("composing, a file model: %q", text)
	}
}

func TestLiveTextCard(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) { s.Overlay.HideLiveText = true })
	steps := cardSteps()
	words := func() (all []string) {
		for _, b := range cardBubblesForTest(a.cachedCard()) {
			all = append(all, b.text)
		}
		return all
	}
	for i, st := range steps[:9] { // to "follow-up-writing"
		st.apply(a)
		switch st.name {
		case "follow-up-recording", "follow-up-writing":
			if w := words(); slices.Contains(w, "shorter") && st.name == "follow-up-recording" || slices.Contains(w, "Ten minutes late") {
				t.Errorf("%d %s: %q", i, st.name, w)
			}
		}
	}
}

// TestLiveLines: Overlay style → Live text layout → Lines, the default
// since 11-09, shows the live text wide from the first word, wrapped, the
// face growing with its lines up to layout.LinesMax and no higher. With
// One line the face grows sideways and the start of what was said
// scrolls away (#3644 FB5; the user, 11-09: the pill should grow in
// lines). Turning "Words as you speak" off and on keeps the chosen layout
// (#7273): it no longer forces Lines.
func TestLiveLines(t *testing.T) {
	a, _, tt := newTestApp(t)
	if !a.prefs.Overlay.LiveLines || !settings.Defaults().Overlay.LiveLines {
		t.Fatal("Lines is not the default")
	}
	a.updateSettings(func(s *settings.Settings) { s.Overlay.LiveLines = false }) // One line, chosen
	if a.settings.Get().Overlay.LiveLines {
		t.Fatal("One line not kept")
	}
	a.navigate("/settings/overlay")
	frames(tt)
	a.sess = session.Snapshot{ID: "s1", State: session.Recording, Partial: "Meet at three"}
	a.refreshSessionOverlay(time.Now())
	if w, h, _ := a.overlaySize(ovRecording); w >= layout.LinesW || h != layout.LiveH {
		t.Fatalf("one line: %d×%d", w, h)
	}
	scrollSettingsToText(tt, "Words as you speak")
	clickControl(t, tt, "Words as you speak") // off, and on again: One line stays (#7273)
	clickControl(t, tt, "Words as you speak")
	frames(tt)
	if a.settings.Get().Overlay.LiveLines {
		t.Fatal("the layout changed while the words went off and on")
	}
	a.refreshSessionOverlay(time.Now())
	_, one, _ := a.overlaySize(ovRecording)
	if w, _, _ := a.overlaySize(ovRecording); w >= layout.LinesW {
		t.Errorf("one line: %d wide", w)
	}
	// The layout control is back (#7273): with the words on, choosing Lines
	// brings the wide face. A segmented control's segments are not pressable
	// in the accessibility tree, so click the "Lines" text as the pointer
	// would.
	scrollSettingsToText(tt, "Live text layout")
	if err := tt.Click("Lines"); err != nil {
		t.Fatalf("Lines: %v (texts %q)", err, tt.Texts())
	}
	frames(tt)
	if !a.settings.Get().Overlay.LiveLines {
		t.Fatal("Lines not chosen")
	}
	a.refreshSessionOverlay(time.Now())
	if w, _, _ := a.overlaySize(ovRecording); w != layout.LinesW {
		t.Errorf("lines: %d wide", w)
	}
	a.sess.Partial = strings.Repeat("and then the meeting moves to Thursday ", 2)
	a.refreshSessionOverlay(time.Now())
	_, some, _ := a.overlaySize(ovRecording)
	a.sess.Partial = strings.Repeat("and then the meeting moves to Thursday ", 200)
	a.refreshSessionOverlay(time.Now())
	_, most, _ := a.overlaySize(ovRecording)
	if !(one < some && some < most) || most != layout.LinesHeight(layout.LinesMax*layout.LineH) {
		t.Errorf("heights: one line %d, a few %d, many %d (most %d)", one, some, most, layout.LinesHeight(layout.LinesMax*layout.LineH))
	}
}

// TestRewriteWritesIntoCard: Rewrite's first answer, when it will end in
// the card, goes to the answer card as the model writes it, the card as
// high as the words so far (it grows with them, #3644 FB41). The recording
// preview stays until then, also with Show live text off and when the answer
// goes in at once (the card switch off).
func TestRewriteWritesIntoCard(t *testing.T) {
	a, _, _ := newTestApp(t)
	s := session.Snapshot{ID: "r1", Kind: store.KindRewrite, State: session.Composing, Card: true, Partial: "make it shorter", Selection: "A long paragraph."}
	a.sess = s
	if m := a.overlayModeNow(); m != ovRecording {
		t.Fatalf("before the first words: mode %v", m)
	}
	s.Draft, s.Title = "Short.", "Shorter"
	a.sess = s
	if m := a.overlayModeNow(); m != ovAnswer {
		t.Fatalf("writing: mode %v", m)
	}
	a.refreshSessionOverlay(time.Now())
	w, h, _ := a.cardSize()
	if v := a.cachedCard(); cardTextForTest(v) != "Short." || !v.Busy || w != layout.CardSizes[0].W || h <= layout.CardChrome || h >= layout.CardChrome+layout.CardBodyMax {
		t.Errorf("the writing card: %q busy %v, %d×%d", cardTextForTest(v), v.Busy, w, h)
	}
	a.prefs.Overlay.HideLiveText = true
	if m := a.overlayModeNow(); m != ovRecording {
		t.Errorf("Show live text off: mode %v", m)
	}
	a.prefs.Overlay.HideLiveText = false
	s.Card = false
	a.sess = s
	if m := a.overlayModeNow(); m != ovRecording {
		t.Errorf("going in at once: mode %v", m)
	}
}

// TestRewriteWritingFollows: as the model writes a long first answer into
// the card, the card's text follows the newest words; it stayed at the
// top, and the answer streamed out of sight below its last line.
func TestRewriteWritingFollows(t *testing.T) {
	a, _, _ := newTestApp(t)
	shortScreen(t, a)
	long := strings.Repeat("The meeting moves to Thursday at three. ", 30)
	s := session.Snapshot{ID: "r1", Kind: store.KindRewrite, State: session.Composing, Card: true, Partial: "make it longer", Selection: "x", Draft: long[:200]}
	snap(a, s)
	tt := hudTester(a.overlayView, a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
	frames(tt)
	s.Draft = long
	snap(a, s)
	frames(tt)
	if st := a.ov.ui.cardScroll; st.MaxY <= 0 || st.Y < st.MaxY-2 {
		t.Errorf("the writing card shows %v of %v: not the newest words", st.Y, st.MaxY)
	}
}

// TestLiveLinesFromStart: with Lines the face is the wide one from the
// moment the recording starts, before any text and while it waits for
// the microphone, so the first word does not make it jump sideways from
// the small pill. The first line has room before a word arrives.
// It does not let the pointer through, and where it is dragged
// it stays as its text grows, as the card does. With One line the pill
// stays small, and takes the pointer too, to be dragged.
func TestLiveLinesFromStart(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.sess = session.Snapshot{ID: "s1", State: session.Recording, Waiting: session.WaitMic}
	a.overlaySync()
	start := a.ov.frame
	if a.ov.w != layout.LinesW || a.ov.h != layout.LiveH || a.ov.passThrough {
		t.Fatalf("waiting for the microphone: %d×%d, pass %v", a.ov.w, a.ov.h, a.ov.passThrough)
	}
	frames(hudTester(a.overlayView, start.Width, start.Height)) // the hint draws in the wide face
	a.sess.Waiting = session.WaitNone
	a.overlaySync()
	if a.ov.frame != start {
		t.Fatalf("the empty preview moved: %+v to %+v", start, a.ov.frame)
	}
	frames(hudTester(a.overlayView, start.Width, start.Height)) // and the empty line
	a.sess.Partial = "Meet at three"
	a.overlaySync()
	if f := a.ov.frame; f != start {
		t.Errorf("the first words moved the preview: %+v to %+v", start, f)
	}
	moveVoice(a, -200, -100)
	bottom := a.ov.frame.Y + a.ov.frame.Height
	a.sess.Partial = strings.Repeat("and then the meeting moves to Thursday ", 12)
	a.overlaySync()
	anchored := layout.Frame(a.ov.area, a.prefs.Overlay, a.ov.w, a.ov.h)
	if f := a.ov.frame; f.X != anchored.X-200 || f.Y+f.Height != bottom || f.Height <= start.Height {
		t.Errorf("dragged, then grown: %+v; anchored %+v", f, anchored)
	}
	a.sess = session.Snapshot{ID: "s2", State: session.Recognizing}
	a.overlaySync()
	if a.ov.mode != ovWorking || a.ov.h != layout.WorkH { // the working capsule
		t.Errorf("working, no text: %s %d×%d", a.ov.mode, a.ov.w, a.ov.h)
	}

	a.prefs.Overlay.HideLiveText = true
	a.sess = session.Snapshot{ID: "hidden", State: session.Recording, Partial: "Not shown"}
	a.overlaySync()
	if a.ov.h != layout.PillH {
		t.Errorf("hidden text reserved space: height %d, want %d", a.ov.h, layout.PillH)
	}
	a.prefs.Overlay.HideLiveText = false

	a.prefs.Overlay.LiveLines = false
	a.sess = session.Snapshot{ID: "s3", State: session.Recording}
	a.overlaySync()
	if a.ov.w >= layout.LinesW || a.ov.h != layout.PillH || a.ov.passThrough {
		t.Errorf("one line: %d×%d, pass %v", a.ov.w, a.ov.h, a.ov.passThrough)
	}
}

// The first answer opens where the recording's bar was dragged.
func TestFirstCardKeepsLiveDrag(t *testing.T) {
	for _, test := range []struct {
		name   string
		notice bool
	}{
		{name: "direct hidden"},
		{name: "notice then hidden", notice: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.showNotice(sessionNotice{text: "Nothing to paste yet."})
			a.closeNotice()
			a.sess = session.Snapshot{ID: "s1", State: session.Recording}
			a.overlaySync()
			moveVoice(a, -200, 100)
			moved := a.ov.frame
			if test.notice {
				a.sess = session.Snapshot{}
				a.showNotice(sessionNotice{text: "Recording finished."})
				a.closeNotice()
			} else {
				a.sess = session.Snapshot{ID: "s1", State: session.Delivering, Pasting: true}
				a.overlaySync()
				a.sess = session.Snapshot{}
			}
			a.answer = answerCard{open: true, kind: store.KindRewrite, text: "Short."}
			a.overlaySync()
			if frame := a.ov.frame; !sameBottom(frame, moved) {
				t.Errorf("the first card lost the recording drag: %+v, want its bottom at %+v", frame, moved)
			}
		})
	}
}

// TestLiveLinesScroll: live text in lines longer than the face takes the
// wheel: the overlay does not let the pointer through, the wheel scrolls
// up to what came before and new words leave it there; back at the end,
// it follows the newest words again. The lines before the last ten were
// out of reach (#3644).
func TestLiveLinesScroll(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.prefs.Overlay.LiveLines = true
	words := strings.Repeat("and then the meeting moves to Thursday ", 40)
	a.sess = session.Snapshot{ID: "s1", State: session.Recording, Partial: words}
	a.overlaySync()
	if a.ov.passThrough {
		t.Fatal("the overflowing text lets the pointer through: the wheel cannot reach it")
	}
	tt := hudTester(a.overlayView, a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
	frames(tt)
	l := &a.ov.ui.lines
	if !l.follow || l.st.MaxY <= 0 || l.st.Y != l.st.MaxY {
		t.Fatalf("at the start: %+v", *l)
	}
	x, y := float32(a.ov.w/2+layout.Pad), float32(a.ov.h+layout.Pad-layout.LivePadY-20)
	tt.Move(x, y)
	tt.Scroll(x, y, 0, -60)
	frames(tt)
	up := l.st.Y
	if l.follow || up >= l.st.MaxY {
		t.Fatalf("after the wheel up: %+v", *l)
	}
	a.sess.Partial = words + "and more words"
	frames(tt)
	if l.st.Y != up || l.follow {
		t.Errorf("new words moved the text read: %v → %v", up, l.st.Y)
	}
	tt.Advance(time.Second)
	tt.Scroll(x, y, 0, 10000)
	frames(tt)
	a.sess.Partial = words + "and more words, and the end"
	frames(tt)
	if !l.follow || l.st.Y != l.st.MaxY {
		t.Errorf("back at the end: %+v", *l)
	}
}

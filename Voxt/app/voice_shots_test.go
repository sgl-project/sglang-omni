package main

import (
	"image/png"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/egoist/mygo/plugins/glass"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// voiceShot is a state of the voice surfaces to picture: its name, the
// session, and anything else to set first.
type voiceShot struct {
	name  string
	s     session.Snapshot
	setup func(a *app)
}

// pillShots are the pill's states, as the
// design board's first four and "Translate: languages".
func pillShots(now time.Time) []voiceShot {
	rec := func(s session.Snapshot) session.Snapshot {
		s.State, s.StartedAt, s.HeardAt, s.Switchable = session.Recording, now, now.Add(-2*time.Second), true
		s.Levels = wave()
		if s.Kind == "" {
			s.Kind = store.KindTranscribe
		}
		return s
	}
	return []voiceShot{
		{"pill-listening", rec(session.Snapshot{}), nil},
		{"pill-listening-selection", rec(session.Snapshot{Selected: true, Over: "The quarterly report is due on Friday, and the numbers still need a check."}), nil},
		{"pill-switched-translate", rec(session.Snapshot{Kind: store.KindTranslate, StartKind: store.KindTranscribe, Selection: "Good morning, team."}), nil},
		{"pill-translate-languages", rec(session.Snapshot{Kind: store.KindTranslate}), nil},
		{"pill-live-text", rec(session.Snapshot{Partial: "So the plan for the release is to finish the onboarding first"}), nil},
		{"pill-starting", session.Snapshot{Kind: store.KindTranscribe, State: session.Recording, StartedAt: now, Waiting: session.WaitMic}, nil},
		{"pill-cleaning-up", session.Snapshot{Kind: store.KindTranscribe, State: session.Composing, HeardAt: now.Add(-3 * time.Second), StoppedAt: now,
			Partial: "So the plan for the release is to finish the onboarding first", Spoken: "So the plan for the release is to finish the onboarding first", CanSkip: true}, nil},
		{"pill-cleaning-up-slow", session.Snapshot{Kind: store.KindTranscribe, State: session.Composing, HeardAt: now.Add(-5 * time.Second), StoppedAt: now.Add(-pillSlowAfter - time.Second),
			Partial: "So the plan for the release is to finish the onboarding first", Spoken: "So the plan for the release is to finish the onboarding first", CanSkip: true}, nil},
		{"pill-translating", session.Snapshot{Kind: store.KindTranslate, State: session.Composing, HeardAt: now.Add(-3 * time.Second)}, nil},
		{"pill-notice-no-speech", session.Snapshot{Kind: store.KindTranscribe, State: session.Done, Problem: &session.Problem{Code: session.ProblemNoSpeech}}, nil},
	}
}

// TestVoiceShots pictures the voice surfaces in each look, each state with the
// light face and the dark one, moving (a frame 0.8 s in), and the
// representative ones again with less motion:
//
//	VOXTNEW_VOICE_SHOTS=/tmp/voice go test -run TestVoiceShots ./app
func TestVoiceShots(t *testing.T) {
	out := os.Getenv("VOXTNEW_VOICE_SHOTS")
	if out == "" {
		t.Skip("set VOXTNEW_VOICE_SHOTS to a directory")
	}
	if err := os.MkdirAll(out, 0o755); err != nil {
		t.Fatal(err)
	}
	now := time.Now()
	shots := pillShots(now)
	// The first states: each in all three looks.
	reduced := map[string]bool{"pill-listening": true, "pill-live-text": true, "pill-switched-translate": true, "pill-translate-languages": true,
		"pill-cleaning-up": true, "pill-cleaning-up-slow": true, "pill-notice-no-speech": true}
	for _, look := range []struct {
		suffix       string
		dark, motion bool
	}{{"light", false, true}, {"dark", true, true}, {"light-reduced-motion", false, false}} {
		for _, st := range shots {
			if !look.motion && !reduced[st.name] {
				continue
			}
			a, _, _ := newTestApp(t)
			a.prefs.Overlay.Dark = look.dark
			a.measureHook = nil // the view measures its texts, as on the Mac
			if st.setup != nil {
				st.setup(a)
			}
			s := st.s
			s.ID = "voice-shot"
			if s.Problem != nil {
				snap(a, session.Snapshot{ID: s.ID, Kind: s.Kind, State: session.Recording})
			}
			snap(a, s)
			if a.ov.mode == ovHidden {
				t.Fatalf("%s: nothing shows", st.name)
			}
			a.prefs.Overlay.Dark = look.dark // the Tab hint's count saves the settings, which read them back
			renderOverlay(t, a)
			voiceShotPNG(t, a, filepath.Join(out, st.name+"-"+look.suffix+".png"), look.dark, look.motion)
		}
	}
}

// voiceShotPNG pictures the overlay's window over a page of text lines,
// with motion 0.8 s into its loops.
func voiceShotPNG(t *testing.T, a *app, path string, dark, motion bool) {
	t.Helper()
	w, h := a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad
	desk, line := ui.RGB(246, 246, 248), ui.RGB(150, 155, 162)
	if dark {
		desk, line = ui.RGB(24, 28, 30), ui.RGB(90, 96, 100)
	}
	radius := faceRadius(a.prefs.Overlay, a.ov.mode, a.ov.h)
	tt := hudTester(func(c *ui.Context) {
		ui.Column(c).Absolute().Fill().Background(desk).Padding(10, 14).Gap(8).Children(func() {
			for j := range 12 {
				ui.Box(c.Key(itoa(j))).Height(6).Width(float32(w) * (0.45 + 0.4*float32((j*37)%10)/10)).Radius(3).Background(line)
			}
		})
		ui.Box(c).Absolute().Left(layout.Pad).Top(layout.Pad).Right(layout.Pad).Bottom(layout.Pad).Radius(radius).Material(glass.Blur{Radius: 8})
		ui.Box(c).Absolute().Fill().Children(func() {
			sessionOverlayView(c, a.ov.projection.drawn(), a.currentSessionOverlayLayout(), a,
				sessionOverlayLocal{Overlay: &a.ov.ui, Card: &a.answer.ui},
				sessionOverlayAnimation{Motion: motion, Phase: 0.8}, a.postSessionOverlayMeasurements, nil)
		})
	}, w, h)
	tt.SetScale(2)
	frames(tt)
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := png.Encode(f, tt.Image()); err != nil {
		t.Fatal(err)
	}
}

// cardShots are overlayShots' cards to keep for the result card's review,
// by the design board's names.
var cardShots = map[string]string{
	"overlay-translate-selection":            "card-translate-selection",
	"overlay-translate-card":                 "card-translate",
	"overlay-translate-card-redo":            "card-translate-changing-language",
	"overlay-translate-card-insert-failed":   "card-insert-failed",
	"overlay-translate-card-cut-off":         "card-cut-off",
	"overlay-rewrite-failed":                 "card-failed",
	"overlay-rewrite-conversation":           "card-rewrite-result",
	"overlay-rewrite-conversation-recording": "card-ask-for-changes-listening",
	"overlay-card-unconfirmed":               "card-unconfirmed",
	"overlay-answer":                         "card-answer",
}

// TestVoiceCardShots pictures the result card, on the light face
// and the dark one (overlayShots' states, kept by cardShots), and the
// inserted bar with its More menu:
//
//	VOXTNEW_VOICE_SHOTS=/tmp/voice go test -run TestVoiceCardShots ./app
func TestVoiceCardShots(t *testing.T) {
	out := os.Getenv("VOXTNEW_VOICE_SHOTS")
	if out == "" {
		t.Skip("set VOXTNEW_VOICE_SHOTS to a directory")
	}
	all := t.TempDir()
	for _, dark := range []bool{false, true} {
		a, _, _ := newTestApp(t)
		a.prefs.Overlay.Dark = dark
		suffix := "light"
		if dark {
			suffix = "dark"
		}
		overlayShots(t, a, all, suffix, dark)
		for from, to := range cardShots {
			b, err := os.ReadFile(filepath.Join(all, from+"-"+suffix+".png"))
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(out, to+"-"+suffix+".png"), b, 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
}

// boxShotNames are boxShots' states to keep for the Ask card's review.
var boxShotNames = map[string]string{
	"overlay-box-recording-selection":  "ask-listening-selection",
	"overlay-box-two-pastes-selection": "ask-quotes-several",
	"overlay-box-typed-images":         "ask-typed-images",
	"overlay-box-first-open-tip":       "ask-first-open",
}

// TestVoiceBoxShots pictures the Ask card, on the light face and
// the dark one: boxShots' states (boxShotNames) and its own: one long
// quote, quotes past boxQuotesShown, and the answer asked for, not yet
// written:
//
//	VOXTNEW_VOICE_SHOTS=/tmp/voice go test -run TestVoiceBoxShots ./app
func TestVoiceBoxShots(t *testing.T) {
	out := os.Getenv("VOXTNEW_VOICE_SHOTS")
	if out == "" {
		t.Skip("set VOXTNEW_VOICE_SHOTS to a directory")
	}
	all := t.TempDir()
	long := "The quarterly report is due on Friday. Revenue grew in every region but the north, where two large accounts moved their renewals into the next quarter.\nMarketing spend came in under budget.\nHiring is behind plan by four roles."
	for _, look := range []struct {
		suffix       string
		dark, motion bool
	}{{"light", false, true}, {"dark", true, true}, {"light-reduced-motion", false, false}} {
		a, _, _ := newTestApp(t)
		dark, suffix := look.dark, look.suffix
		a.prefs.Overlay.Dark = dark
		a.prefs.Appearance.ReduceMotion = !look.motion
		boxShots(t, a, all, suffix, dark)
		for from, to := range boxShotNames {
			if !look.motion && from != "overlay-box-recording-selection" {
				continue
			}
			b, err := os.ReadFile(filepath.Join(all, from+"-"+suffix+".png"))
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(out, to+"-"+suffix+".png"), b, 0o644); err != nil {
				t.Fatal(err)
			}
		}
		for _, st := range []struct {
			name  string
			setup func()
		}{
			{"ask-quote-long", func() {
				a.box.session = "shot-box"
				a.box.target = proto.App{PID: 42, BundleID: "notion.id", Name: "Notion"}
				snap(a, session.Snapshot{ID: "shot-box", Kind: store.KindRewrite, State: session.Recording, Selection: long})
			}},
			{"ask-quotes-folded", func() {
				a.box.session = "shot-box"
				a.box.target = proto.App{PID: 42, BundleID: "notion.id", Name: "Notion"}
				for _, p := range []string{"first", "second", "third", "fourth"} {
					a.boxPasteText(p + " paste\nline two\nline three\nline four")
				}
				snap(a, session.Snapshot{ID: "shot-box", Kind: store.KindRewrite, State: session.Recording, Selection: "the selected sentence"})
			}},
			{"ask-streaming", func() {
				a.box.session = "shot-box"
				snap(a, session.Snapshot{ID: "shot-box", Kind: store.KindRewrite, State: session.Recording, Selection: "hey, the release slips to thursday, sorry!"})
				snap(a, session.Snapshot{ID: "shot-box", Kind: store.KindRewrite, State: session.Composing, Card: true, Raw: "make it more formal",
					Selection: "hey, the release slips to thursday, sorry!", Draft: "I apologize: the release will move to Thursday"})
			}},
			{"ask-generating", func() {
				a.box.session = "shot-box"
				snap(a, session.Snapshot{ID: "shot-box", Kind: store.KindRewrite, State: session.Recording, Selection: "hey, the release slips to thursday, sorry!"})
				snap(a, session.Snapshot{ID: "shot-box", Kind: store.KindRewrite, State: session.Composing, Card: true, Raw: "make it more formal",
					Selection: "hey, the release slips to thursday, sorry!"})
			}},
		} {
			if !look.motion && st.name != "ask-generating" {
				continue
			}
			a.box = rewriteBox{open: true, shown: true}
			st.setup()
			desk := ui.RGB(246, 246, 248)
			if dark {
				desk = ui.RGB(30, 31, 36)
			}
			tt := boxShotTester(a, desk, dark)
			f, err := os.Create(filepath.Join(out, st.name+"-"+suffix+".png"))
			if err != nil {
				t.Fatal(err)
			}
			png.Encode(f, tt.Image())
			f.Close()
		}
	}
}

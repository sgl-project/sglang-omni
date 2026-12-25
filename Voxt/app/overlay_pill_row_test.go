package main

import (
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// A clock tick must not resize the window while the view measures new text.
func TestRecordingPillKeepsWidthAcrossTicks(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.prefs.Overlay.ShowTime, a.prefs.Overlay.LiveLines = true, false
	start := time.Now()
	snap(a, session.Snapshot{Kind: store.KindTranscribe, State: session.Recording, StartedAt: start, HeardAt: start})
	renderOverlay(t, a)
	for _, seconds := range []int{9, 10, 59, 60, 599, 600} {
		a.refreshSessionOverlay(start.Add(time.Duration(seconds) * time.Second))
		width, _, exact := a.overlaySize(ovRecording)
		if width != a.ov.w || !exact {
			t.Errorf("at %s: width %d, exact %v; want measured width %d", a.ov.projection.view.Pill.ElapsedText, width, exact, a.ov.w)
		}
	}
}

// TestPillRowKeepsItsWidthWhenWorking: when the recording turns to work,
// the pill's row stays as wide as it was and centred, so its icon keeps
// its place on the screen (the window is centred there) and the skip
// capsule ends where the waveform's slot did: with the live text in lines
// or on one line, with the time, and without live text.
func TestPillRowKeepsItsWidthWhenWorking(t *testing.T) {
	for _, tc := range []struct {
		name        string
		lines, time bool
		text        string
	}{
		{"lines", true, false, "Meet at three tomorrow, no, on Thursday"},
		{"one line", false, false, "Meet at three tomorrow"},
		{"one line with the time", false, true, "Meet at three tomorrow"},
		{"no live text", false, false, ""},
		{"no live text with the time", false, true, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.prefs.Overlay.LiveLines, a.prefs.Overlay.ShowTime = tc.lines, tc.time
			now := time.Now()
			rec := session.Snapshot{ID: "s1", Kind: store.KindTranscribe, State: session.Recording, StartedAt: now, HeardAt: now,
				Levels: wave(), Partial: tc.text}
			recognising := rec
			recognising.State, recognising.StoppedAt = session.Recognizing, now.Add(5*time.Second)
			composing := recognising
			composing.State, composing.CanSkip, composing.Spoken = session.Composing, true, tc.text+"."
			// x of label's left and right edges from the window's middle.
			find := func(s session.Snapshot, labels ...string) [][2]float32 {
				t.Helper()
				snap(a, s)
				a.refreshSessionOverlay(now)
				w, h := a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad
				tt := hudTester(func(c *ui.Context) {
					sessionOverlayView(c, &a.ov.projection.view, a.currentSessionOverlayLayout(), a,
						sessionOverlayLocal{Overlay: &a.ov.ui, Card: &a.answer.ui}, sessionOverlayAnimation{},
						a.postSessionOverlayMeasurements, func() { a.ov.reveal = false })
				}, w, h)
				tt.Frame()
				tt.Frame()
				var out [][2]float32
				for _, label := range labels {
					r, ok := tt.Find(label)
					if !ok {
						t.Fatalf("no %q in the %s pill", label, s.State)
					}
					mid := float32(w) / 2
					out = append(out, [2]float32{r.X - mid, r.X + r.W - mid})
				}
				return out
			}
			near := func(a, b float32) bool { return a-b < 0.75 && b-a < 0.75 }
			title := i18n.T("Transcribe")
			skip := i18n.T("Use transcript")
			r := find(rec, title, i18n.T("Input level"))
			icon, slotEnd := r[0][0], r[1][1]+(layout.WaveSlotW-layout.WaveW)/2
			if got := find(recognising, title)[0][0]; !near(got, icon) {
				t.Errorf("recognising: the icon at %.1f from the middle, %.1f while recording", got, icon)
			}
			c := find(composing, title, skip)
			if !near(c[0][0], icon) {
				t.Errorf("with the skip capsule: the icon at %.1f from the middle, %.1f while recording", c[0][0], icon)
			}
			if !tc.time && !near(c[1][1], slotEnd) {
				t.Errorf("the skip capsule ends at %.1f from the middle, the waveform's slot at %.1f", c[1][1], slotEnd)
			}
		})
	}
}

// TestPillAlignment: Overlay.Align places the pill's row alike on both
// faces: centred by default, at the left where the text starts with
// "left" (wall 181: the dark face centred the row over text at the left,
// the light face did not).
func TestPillAlignment(t *testing.T) {
	title := i18n.T("Transcribe")
	at := func(dark bool, align string) float32 {
		t.Helper()
		a, _, _ := newTestApp(t)
		a.prefs.Overlay.LiveLines, a.prefs.Overlay.Dark, a.prefs.Overlay.Align = true, dark, align
		now := time.Now()
		snap(a, session.Snapshot{ID: "s1", Kind: store.KindTranscribe, State: session.Recording, StartedAt: now, HeardAt: now,
			Levels: wave(), Partial: "Meet at three tomorrow, no, on Thursday"})
		a.refreshSessionOverlay(now)
		w, h := a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad
		tt := hudTester(func(c *ui.Context) {
			sessionOverlayView(c, &a.ov.projection.view, a.currentSessionOverlayLayout(), a,
				sessionOverlayLocal{Overlay: &a.ov.ui, Card: &a.answer.ui}, sessionOverlayAnimation{},
				a.postSessionOverlayMeasurements, func() { a.ov.reveal = false })
		}, w, h)
		tt.Frame()
		tt.Frame()
		r, ok := tt.Find(title)
		if !ok {
			t.Fatalf("dark=%v align=%q: no %q in the pill", dark, align, title)
		}
		return r.X
	}
	near := func(a, b float32) bool { return a-b <= 0.75 && b-a <= 0.75 }
	centred, left := at(false, ""), at(false, settings.AlignLeft)
	if dark := at(true, ""); !near(centred, dark) {
		t.Errorf("centred: the row starts at %.1f on the dark face, %.1f on the light one", dark, centred)
	}
	if dark := at(true, settings.AlignLeft); !near(left, dark) {
		t.Errorf("left: the row starts at %.1f on the dark face, %.1f on the light one", dark, left)
	}
	if centred <= left+20 {
		t.Errorf("the centred row starts at %.1f, the left one at %.1f", centred, left)
	}
}

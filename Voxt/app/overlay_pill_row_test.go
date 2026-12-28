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

// TestPillWorksAsACapsule: when the recording ends, the bar becomes the
// capsule, layout.WorkH high, with the glowing word and no mode name, time,
// live text or thinking level, whatever the bar showed (lines or one line,
// the time or not). Use transcript shows as soon as the language model
// polishes; × shows only once the work is slow (pillSlowAfter).
func TestPillWorksAsACapsule(t *testing.T) {
	for _, tc := range []struct {
		name        string
		lines, time bool
		text        string
	}{
		{"lines", true, false, "Meet at three tomorrow, no, on Thursday"},
		{"one line with the time", false, true, "Meet at three tomorrow"},
		{"no live text", false, false, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.prefs.Overlay.LiveLines, a.prefs.Overlay.ShowTime = tc.lines, tc.time
			now := time.Now()
			composing := session.Snapshot{ID: "s1", Kind: store.KindTranscribe, State: session.Composing, StartedAt: now.Add(-9 * time.Second),
				HeardAt: now.Add(-8 * time.Second), StoppedAt: now.Add(-2 * time.Second), CanSkip: true, Partial: tc.text, Spoken: tc.text + "."}
			draw := func(s session.Snapshot) *ui.Tester {
				t.Helper()
				snap(a, session.Snapshot{ID: "s1", Kind: store.KindTranscribe, State: session.Recording, StartedAt: s.StartedAt})
				snap(a, s)
				a.refreshSessionOverlay(now)
				tt := hudTester(func(c *ui.Context) {
					sessionOverlayView(c, &a.ov.projection.view, a.currentSessionOverlayLayout(), a,
						sessionOverlayLocal{Overlay: &a.ov.ui, Card: &a.answer.ui}, sessionOverlayAnimation{},
						a.postSessionOverlayMeasurements, func() { a.ov.reveal = false })
				}, a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
				tt.Frame()
				tt.Frame()
				return tt
			}
			tt := draw(composing)
			if a.ov.h != layout.WorkH {
				t.Errorf("the capsule is %d high, want %d", a.ov.h, layout.WorkH)
			}
			if !tt.HasText(i18n.T("Transcribing")) {
				t.Errorf("no glowing word: %q", firstTexts(tt))
			}
			if !tt.HasText(i18n.T("Use transcript")) {
				t.Errorf("no Use transcript while polishing: %q", firstTexts(tt))
			}
			for _, gone := range []string{i18n.T("Transcribe"), "0:09", "0:07"} {
				if tt.HasText(gone) {
					t.Errorf("the capsule shows %q: %q", gone, firstTexts(tt))
				}
			}
			if tc.text != "" && tt.HasText(tc.text) {
				t.Errorf("the capsule shows what was said")
			}
			if _, ok := tt.Find(i18n.T("Cancel")); ok {
				t.Errorf("× shows while the work is not slow: %q", firstTexts(tt))
			}
			slow := composing
			slow.StoppedAt = now.Add(-pillSlowAfter - time.Second)
			tt = draw(slow)
			if !tt.HasText(i18n.T("Use transcript")) {
				t.Errorf("slow: Use transcript went away: %q", firstTexts(tt))
			}
			r, ok := tt.Find(i18n.T("Cancel"))
			if !ok {
				t.Fatalf("slow: no ×: %q", firstTexts(tt))
			}
			if right := float32(layout.Pad + a.ov.w); r.X+r.W > right || a.ov.h != layout.WorkH {
				t.Errorf("slow: × ends at %v, the capsule (%d high) at %v", r.X+r.W, a.ov.h, right)
			}
		})
	}
}

// TestPillAlignment: the capture bar's row starts at the left, as its
// text does, on both faces, whatever Overlay.Align says (one axis,
// no row centred; wall 181: the dark face centred the row over text at
// the left, the light face did not).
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
	left := at(false, settings.AlignLeft)
	for _, look := range []struct {
		dark  bool
		align string
	}{{false, ""}, {true, ""}, {true, settings.AlignLeft}} {
		if x := at(look.dark, look.align); !near(x, left) {
			t.Errorf("dark=%v align=%q: the row's words start at %.1f, not %.1f", look.dark, look.align, x, left)
		}
	}
	if left > float32(layout.Pad+layout.PillPadX+layout.IconSlot+layout.Gap)+1 {
		t.Errorf("the row's words start at %.1f: not after the icon at the left", left)
	}
}

// TestPillHasNoRecordingTime: the bar never shows how long it has recorded,
// not even with overlay.showTime on from an earlier Voxt.
func TestPillHasNoRecordingTime(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.prefs.Overlay.ShowTime = true
	now := time.Now()
	heard := now.Add(-75 * time.Second)
	snap(a, session.Snapshot{ID: "s1", Kind: store.KindTranscribe, State: session.Recording, StartedAt: heard, HeardAt: heard, Levels: wave()})
	a.refreshSessionOverlay(now)
	tt := hudTester(func(c *ui.Context) {
		sessionOverlayView(c, &a.ov.projection.view, a.currentSessionOverlayLayout(), a,
			sessionOverlayLocal{Overlay: &a.ov.ui, Card: &a.answer.ui}, sessionOverlayAnimation{},
			a.postSessionOverlayMeasurements, func() { a.ov.reveal = false })
	}, a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
	tt.Frame()
	if !has(tt, "Transcribe") || has(tt, "1:15") {
		t.Errorf("the bar shows %q", tt.Texts())
	}
}

// TestLivePreviewWorkingTitle keeps the status centered even when Cancel appears.
// Translate's recording preview is covered by TestSelectedTextTranslationKeepsPreview.
func TestLivePreviewWorkingTitle(t *testing.T) {
	for _, kind := range []store.Kind{store.KindTranscribe} {
		a, _, _ := newTestApp(t)
		s := session.Snapshot{ID: "voice", State: session.Recording, Kind: kind, Partial: "Meet at three"}
		snap(a, s)
		s.State = session.Recognizing
		for _, elapsed := range []time.Duration{0, time.Minute} {
			s.StoppedAt = time.Now().Add(-elapsed)
			snap(a, s)
			w := a.ov.frame.Width
			tt := hudTester(a.overlayView, w, a.ov.frame.Height)
			frames(tt)
			label := a.ov.projection.view.Pill.WorkingLabel
			r, ok := tt.Find(label)
			if delta := r.X + r.W/2 - float32(w)/2; !ok || delta < -1 || delta > 1 {
				t.Errorf("%s after %s: %q at %+v, want centered in %d", kind, elapsed, label, r, w)
			}
			if cancel, found := tt.Find("Cancel"); elapsed > 0 && (!found || cancel.X <= r.X+r.W) {
				t.Errorf("%s: Cancel not on the right: %+v", kind, cancel)
			}
		}
	}
}

// TestLivePreviewGrowth samples the visible face, not the native window that
// already reserves the destination size before the animation begins.
func TestLivePreviewGrowth(t *testing.T) {
	for _, motion := range []bool{true, false} {
		a, _, _ := newTestApp(t)
		snap(a, session.Snapshot{ID: "voice", State: session.Recording, Kind: store.KindTranscribe, Partial: "First line"})
		model := a.currentSessionOverlayLayout()
		height := model.Height
		tt := hudTester(func(c *ui.Context) {
			sessionOverlayView(c, &a.ov.projection.view, model, a,
				sessionOverlayLocal{Overlay: &a.ov.ui, Card: &a.answer.ui}, sessionOverlayAnimation{Motion: motion}, nil, nil)
		}, model.Width+2*layout.Pad, height+layout.LineH+2*layout.Pad)
		tt.Frame()
		model.Height += layout.LineH
		tt.Frame()
		tt.Advance(120 * time.Millisecond)
		tt.Frame()
		grown := a.ov.ui.face.h - float32(height)
		t.Logf("motion %v at 120 ms: %.2f of %d points", motion, grown, layout.LineH)
		if motion && (grown <= 0 || grown >= layout.LineH/2) || !motion && grown != layout.LineH {
			t.Errorf("motion %v: grew %v of %d points at 120 ms", motion, grown, layout.LineH)
		}
		tt.Advance(400 * time.Millisecond)
		tt.Frame()
		if got := a.ov.ui.face.h; got != float32(model.Height) {
			t.Errorf("motion %v: settled at %v, want %d", motion, got, model.Height)
		}
	}
}

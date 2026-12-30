package main

import (
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestSettingsPreviews: the previews show what the settings are now.
func TestSettingsPreviews(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400)
	a.navigate("/settings/translate")
	a.updateSettings(func(s *settings.Settings) { s.Features.Translate.ShowCard = false })
	frames(tt)
	if !has(tt, "Typed where your cursor is") || has(tt, "Shown to you first. Nothing is inserted until you choose") {
		t.Errorf("typed: %q", tt.Texts())
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.Translate.ShowCard = true })
	frames(tt)
	if has(tt, "Typed where your cursor is") || !has(tt, "Shown to you first. Nothing is inserted until you choose") {
		t.Errorf("a card: %q", tt.Texts())
	}
	a.navigate("/settings/appearance")
	frames(tt)
	for _, preview := range []string{"Preview of the recording bar", "Preview of the window"} {
		if _, ok := tt.Find(preview); !ok {
			t.Errorf("no %q", preview)
		}
	}
	before := tt.Image()
	a.updateSettings(func(s *settings.Settings) { s.Overlay.Opacity = 0.6 })
	frames(tt)
	if same(before.Pix, tt.Image().Pix) {
		t.Error("the opacity does not show in the preview")
	}
}

// The recording preview used to lose its stop button and text at the right edge.
func TestRecordingBarPreviewFits(t *testing.T) {
	form := overlayForm{liveText: true, liveLayout: 1, opacity: 1, margin: 48, radius: 20}
	state := settingsOverlayViewState{Dark: true, Palette: "#ffc21a"}
	tt := ui.NewTester(func(c *ui.Context) {
		overlayPreview(c, &state, &form)
	}, 493, barPreviewH)
	for _, width := range []int{493, 380, 700} {
		tt.SetSize(width, barPreviewH)
		frames(tt)
		view, _ := form.preview(&state)
		r, ok := tt.Find(view.Pill.LiveText)
		if !ok || r.X < 20 || r.X+r.W > float32(width)-16 {
			t.Errorf("preview text at width %d: %+v", width, r)
		}
	}
}

// TestCardSwitch: each feature's settings have the switch for the card, beside
// the preview that follows it. How it works lists the change once and puts it
// back, and the search finds the switch.
func TestCardSwitch(t *testing.T) {
	const name, first = "Show the result in a card", "Shown to you first. Nothing is inserted until you choose"
	for _, feature := range []string{"transcribe", "translate", "rewrite"} {
		t.Run(feature, func(t *testing.T) {
			a, tt := pageTester(t, "/settings/"+feature)
			note := "Review the result before inserting it. When off, Voxt types at the cursor. If text is selected, choose Replace in the card."
			if feature == "rewrite" {
				note = "Review the result before inserting it. When off, Voxt tries to replace selected text or type at the cursor. If it can’t, the result stays in the card."
			}
			if !hasExact(tt, note) {
				t.Errorf("the card switch should explain what happens to selected text: %q", note)
			}
			was := a.prefs.Features.ShowsCard(feature)
			for _, want := range []bool{!was, was, !was} {
				clickControl(t, tt, name)
				frames(tt)
				if got := a.prefs.Features.ShowsCard(feature); got != want {
					t.Fatalf("the switch wrote %v, want %v", got, want)
				}
				if has(tt, first) != want {
					t.Fatalf("card %v, preview: %q", want, tt.Texts())
				}
			}
			changes := buildLabChanges(i18n.NewTranslator("en"), a.prefs, nil)
			if len(changes) != 1 || !strings.HasPrefix(changes[0].Text, name) || changes[0].Path != "/settings/"+feature {
				t.Fatalf("How it works lists %+v", changes)
			}
			a.revertLabChange(changes[0].ID)
			if a.prefs.Features.ShowsCard(feature) != was {
				t.Error("not put back")
			}
			a.settingsForm.search = "in a card"
			frames(tt)
			if !has(tt, name) {
				t.Errorf("the search has no switch: %q", tt.Texts())
			}
		})
	}
}

func same(a, b []uint8) bool { return string(a) == string(b) }

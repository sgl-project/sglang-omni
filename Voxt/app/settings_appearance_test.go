package main

import (
	"context"
	"fmt"
	"image/png"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"testing/synctest"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/transcriptpreview"
)

func TestAppearancePalette(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/appearance")
	frames(tt)
	if !hasExact(tt, "Accent colour") || hasExact(tt, "Reset color") {
		t.Fatal("the color editor should start folded")
	}
	if !hasExact(tt, "Default") {
		t.Fatal("the original palette should say Default instead of showing a custom color")
	}
	colorRow, colorOK := tt.Find("Accent colour")
	themeRow, themeOK := tt.Find("Theme")
	if !colorOK || !themeOK || math.Abs(float64(colorRow.X-themeRow.X)) > 1 {
		t.Fatalf("the Accent colour and Theme rows should share a leading edge: %v and %v", colorRow, themeRow)
	}
	x, y := colorRow.X+160, colorRow.Y+colorRow.H/2
	before := tt.Image().RGBAAt(int(x), int(y))
	tt.Move(x, y)
	frames(tt)
	if after := tt.Image().RGBAAt(int(x), int(y)); after != before {
		t.Fatalf("hover changed the Color row background from %v to %v", before, after)
	}
	if hasExact(tt, "Reset color") {
		t.Fatal("hover opened the color editor")
	}
	tt.ClickAt(colorRow.X+colorRow.W-12, y) // the Default label
	frames(tt)
	if !hasExact(tt, "Reset color") {
		t.Fatal("clicking the Default label did not open the editor")
	}
	tt.ClickAt(colorRow.X+5, y) // the title
	frames(tt)
	if hasExact(tt, "Reset color") {
		t.Fatal("clicking the Color title did not close the editor")
	}
	tt.ClickAt(colorRow.X+5, y)
	frames(tt)
	click(t, tt, "#FFC21A")
	frames(tt)
	if ap := a.settings.Get().Appearance; ap.Palette != "#ffc21a" || ap.Theme != settings.ThemeSystem {
		t.Fatalf("saved custom color = %+v", ap)
	}
	if hasExact(tt, "Default") || !hasExact(tt, "Custom") {
		t.Fatal("the chosen custom color should say Custom instead of Default")
	}
	click(t, tt, "Dark")
	if ap := a.settings.Get().Appearance; ap.Palette != "#ffc21a" || ap.Theme != settings.ThemeDark {
		t.Fatalf("saved dark appearance = %+v", ap)
	}
	// The overlays follow the Dark theme (wall 181) and the custom color.
	layout := a.currentSessionOverlayLayout()
	if got := tok(overlayTheme(layout.Palette, layout.DarkFace)); !layout.DarkFace || *got != *paletteTokens("#ffc21a", true) {
		t.Fatalf("dark overlay = %+v (dark %v)", got, layout.DarkFace)
	}
	tt.SetSize(windowMinWidth, windowMinHeight)
	a.updateSettings(func(s *settings.Settings) { s.Appearance.Scale = 1.25 })
	scrollSettingsToText(tt, "Reset color")
	click(t, tt, "Reset color")
	if ap := a.settings.Get().Appearance; ap.Palette != settings.DefaultPalette || ap.Scale != 1.25 {
		t.Fatalf("reset appearance at minimum window size = %+v", ap)
	}
	if !hasExact(tt, "Default") {
		t.Fatal("resetting the color did not restore the Default indicator")
	}
	a.navigate("/settings/general")
	a.navigate("/settings/appearance")
	frames(tt)
	if hasExact(tt, "Reset color") {
		t.Fatal("the color editor should fold when the section reopens")
	}
}

func TestSystemAppearanceIsPreserved(t *testing.T) {
	a, _, tt := newTestApp(t)
	checkBackground := func(dark bool) {
		t.Helper()
		frames(tt)
		want := ui.Hex("#FFFCF5")
		if dark {
			want = ui.Hex("#151515")
		}
		got := tt.Image().RGBAAt(windowWidth-4, windowHeight-4)
		if got.R != want.R || got.G != want.G || got.B != want.B {
			t.Fatalf("background = %v, want %v (dark = %v)", got, want, dark)
		}
	}
	tt.SetDark(true)
	checkBackground(true)
	a.navigate("/settings/appearance")
	click(t, tt, "Dark")
	if got := a.settings.Get().Appearance.Theme; got != settings.ThemeDark {
		t.Fatalf("clicking Dark over a dark system theme saved %q", got)
	}
	tt.SetDark(false)
	a.settingsOpen = false
	checkBackground(true)
	a.navigate("/settings/appearance")
	frames(tt)
	if err := tt.ClickControl("Automatic"); err != nil {
		t.Fatal(err)
	}
	if got := a.settings.Get().Appearance.Theme; got != settings.ThemeSystem {
		t.Fatalf("returning to Automatic saved %q", got)
	}
	a.settingsOpen = false
	checkBackground(false)
	tt.SetDark(true)
	checkBackground(true)
}

// TestColoursAreTheDesign: docs/colours.md's values, not adjusted. Text,
// fills and lines are one ink at an opacity; blended on a white card or on
// the dark window they are the colours the design states.
func TestColoursAreTheDesign(t *testing.T) {
	light, dark := paletteTokens("", false), paletteTokens("", true)
	for _, c := range []struct {
		name      string
		got       ui.Color
		want      string
		on        ui.Color
		tolerance int
	}{
		{"light text", light.Text, "#2E2E2E", light.Raised, 1},
		{"light icon buttons", light.Text70, "#585858", light.Raised, 1},
		{"light description", light.Text2, "#626262", light.Raised, 1},
		{"light group name", light.Text3, "#6E6E6E", light.Raised, 1},
		{"dark text", dark.Text, "#D8D8D8", dark.Bg, 1},
		{"dark icon buttons", dark.Text70, "#B0B0B0", dark.Bg, 1},
		{"dark description", dark.Text2, "#9E9E9E", dark.Bg, 1},
		{"dark group name", dark.Text3, "#8F8F8F", dark.Bg, 1},
		{"light window", light.Bg, "#FFFCF5", light.Bg, 0},
		{"dark window", dark.Bg, "#151515", dark.Bg, 0},
		{"light green", light.Accent, "#007E68", light.Bg, 0},
		{"dark green", dark.Accent, "#2BCFAC", dark.Bg, 0},
		{"light green text", light.AccentInk, "#007E68", light.Bg, 0},
		{"dark green text", dark.AccentInk, "#5DF0CE", dark.Bg, 0},
		{"light Lab", light.Lab, "#6B4FD8", light.Bg, 0},
		{"dark Lab", dark.Lab, "#B3A3FF", dark.Bg, 0},
	} {
		got, want := c.got.Over(c.on), ui.Hex(c.want)
		for _, d := range []int{int(got.R) - int(want.R), int(got.G) - int(want.G), int(got.B) - int(want.B)} {
			if d < -c.tolerance || d > c.tolerance {
				t.Errorf("%s = %v, want %s", c.name, got, c.want)
				break
			}
		}
	}
}

// The default palette is the design's green, in existing installations and
// a fresh setup alike.
func TestDefaultPaletteIsTheDesignGreen(t *testing.T) {
	upgraded, err := settings.Migrate([]byte(`{"version":4,"appearance":{"theme":"system","scale":1}}`))
	if err != nil {
		t.Fatal(err)
	}
	for _, seed := range []string{"", settings.Defaults().Appearance.Palette, upgraded.Appearance.Palette} {
		for _, dark := range []bool{false, true} {
			th := ui.Theme{Dark: dark}
			styleTheme(&th, seed)
			if tok(&th) != paletteTokens("", dark) {
				t.Errorf("seed %q dark=%t: not the default colors", seed, dark)
			}
		}
	}
}

func TestInterfaceSizeSteps(t *testing.T) {
	a, _, tt := newTestApp(t)
	frames(tt)
	check := func(want float64) {
		t.Helper()
		frames(tt)
		model := a.appearanceSettingsModel()
		if len(model.ScaleOptions) > 5 || !slices.Contains(model.ScaleValues, 1.0) {
			t.Fatalf("compact presets: %v", model.ScaleOptions)
		}
		if got, saved := a.prefs.Appearance.Scale, a.settings.Get().Appearance.Scale; got != want || saved != want || model.ScaleValues[model.Scale] != want {
			t.Fatalf("size: live %g, saved %g, shown %g, want %g", got, saved, model.ScaleValues[model.Scale], want)
		}
	}
	steps := []float64{0.9, 0.95, 1, 1.05, 1.1, 1.15, 1.2, 1.25}
	if got := a.appearanceSettingsModel().ScaleSteps; !slices.Equal(got, steps) {
		t.Fatalf("steps %v, want %v", got, steps)
	}
	for range 3 {
		a.adjustInterfaceScale(-1)
	}
	check(0.9)
	for _, step := range steps[1:] {
		a.adjustInterfaceScale(1)
		check(step)
	}
	a.adjustInterfaceScale(1)
	check(1.25)
	a.adjustInterfaceScale(0)
	check(1)

	// Deliver the first save's notifications between the second and third presses.
	var queued []func()
	a.postQueue = func(fn func()) { queued = append(queued, fn) }
	a.adjustInterfaceScale(1)
	frames(tt)
	first := queued
	queued = nil
	a.adjustInterfaceScale(1)
	frames(tt)
	for _, notify := range first {
		notify()
	}
	a.adjustInterfaceScale(1)
	frames(tt)
	a.postQueue = nil
	for _, notify := range queued {
		notify()
	}
	check(1.15)

	store := a.settings
	a.settings = lostSave{store, fmt.Errorf("disk full")}
	a.adjustInterfaceScale(-1)
	check(1.15)
	a.settings = store
}

func TestInterfaceSizePicker(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.setInterfaceScale(1.05)
	var queued []func()
	a.postQueue = func(fn func()) { queued = append(queued, fn) }
	selectSize := func(scale float64) {
		t.Helper()
		// The segmented control writes its index before invoking the action.
		a.scale = slices.Index(a.appearanceSettingsModel().ScaleValues, scale)
		a.setInterfaceScale(scale)
	}
	check := func(want float64) {
		t.Helper()
		model := a.appearanceSettingsModel()
		if a.scale != model.Scale || model.ScaleValues[model.Scale] != want {
			t.Errorf("picker index %d, want index %d for %g in %v", a.scale, model.Scale, want, model.ScaleValues)
		}
	}
	selectSize(1.10)
	check(1.10)
	for _, fn := range queued {
		fn()
	}
	a.postQueue = nil
	a.settings = lostSave{a.settings, fmt.Errorf("disk full")}
	selectSize(1.25)
	check(1.10)
}

// Block before the store takes its write lock, so a later save could overtake it.
type heldScaleSave struct {
	settings.Service
	release <-chan struct{}
}

func (s heldScaleSave) Update(ctx context.Context, edit func(*settings.Settings)) error {
	<-s.release
	return s.Service.Update(ctx, edit)
}

func TestInterfaceSizeSaveOrder(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		store := settings.NewMemory()
		release := make(chan struct{})
		a := &app{}
		a.prefs = store.Get()
		a.settings = heldScaleSave{store, release}
		// With no window async runs inline. Start each edit separately and
		// let it reach its first blocking operation before the next edit.
		go a.setInterfaceScale(1.05)
		synctest.Wait()
		a.settings = store
		go a.setInterfaceScale(1.10)
		synctest.Wait()
		if live, saved := a.prefs.Appearance.Scale, store.Get().Appearance.Scale; live != 1.10 || saved != 1 {
			t.Errorf("first save held: live %g, saved %g, want 1.10 and 1", live, saved)
		}
		close(release)
		synctest.Wait()
		if live, saved := a.prefs.Appearance.Scale, store.Get().Appearance.Scale; live != 1.10 || saved != 1.10 {
			t.Errorf("both saves done: live %g, saved %g, want 1.10 for both", live, saved)
		}
	})
}

func TestInterfaceSizeResetOrder(t *testing.T) {
	for _, reset := range []struct {
		name string
		fn   func(*app)
	}{
		{"resetLook", (*app).resetLook},
		{"resetSettings", (*app).resetSettings},
	} {
		t.Run(reset.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				store := settings.NewMemory()
				a := &app{}
				a.prefs = store.Get()
				hold := func(want float64, first func(), later ...func()) {
					t.Helper()
					release := make(chan struct{})
					a.settings = heldScaleSave{store, release}
					go first()
					synctest.Wait()
					a.settings = store
					for _, edit := range later {
						go edit()
						synctest.Wait()
					}
					if got := a.prefs.Appearance.Scale; got != want {
						t.Errorf("live size while blocked %g, want %g", got, want)
					}
					close(release)
					synctest.Wait()
					if live, saved := a.prefs.Appearance.Scale, store.Get().Appearance.Scale; live != want || saved != want {
						t.Errorf("after release: live %g, saved %g, want %g", live, saved, want)
					}
				}
				zoom := func() { a.setInterfaceScale(1.05) }
				restore := func() { reset.fn(a) }
				hold(1, func() { a.setTheme(settings.ThemeDark) }, restore)
				if got, want := store.Get().Appearance.Theme, settings.Defaults().Appearance.Theme; got != want {
					t.Errorf("a delayed theme save undid the reset: saved %q, want %q", got, want)
				}
				hold(1, zoom, restore, func() { a.setTheme(settings.ThemeDark) })
				if got := store.Get().Appearance.Theme; got != settings.ThemeDark {
					t.Errorf("a delayed reset replaced the newer theme with %q", got)
				}
				hold(1.05, restore, zoom)
			})
		})
		t.Run(reset.name+"/lateNotification", func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.setTheme(settings.ThemeDark)
			var pending []func()
			a.postQueue = func(fn func()) { pending = append(pending, fn) }
			a.setInterfaceScale(1.05)
			a.postQueue = nil
			if len(pending) == 0 || a.settings.Get().Appearance.Scale != 1.05 {
				t.Fatal("expected a committed zoom with its notification held")
			}
			reset.fn(a)
			if a.pendingScaleSaves != 1 || a.settings.Get().Appearance.Scale != 1 {
				t.Fatal("reset did not finish before notification delivery")
			}
			for _, fn := range pending {
				fn()
			}
			live, saved := a.prefs.Appearance, a.settings.Get().Appearance
			if a.pendingScaleSaves != 0 || live.Scale != 1 || saved.Scale != 1 || live.Theme != saved.Theme {
				t.Errorf("after delayed zoom: live %g/%s, saved %g/%s", live.Scale, live.Theme, saved.Scale, saved.Theme)
			}
			if err := a.settings.Update(context.Background(), func(s *settings.Settings) { s.Appearance.Scale = 1.1 }); err != nil {
				t.Fatal(err)
			}
			if got := a.prefs.Appearance.Scale; got != 1.1 {
				t.Errorf("a later settings change was ignored: got %g, want 1.1", got)
			}
		})
	}
}

func TestLateAppearancePreviewSavePreservesOtherSettings(t *testing.T) {
	a, _, _ := newTestApp(t)
	before := a.settings.Get()
	if err := a.settings.Update(context.Background(), func(s *settings.Settings) {
		s.Appearance.Palette = "#b25280"
	}); err != nil {
		t.Fatal(err)
	}
	paletteSaved := a.settings.Get()
	a.updateSettings(func(s *settings.Settings) {
		s.Appearance.WindowTransparency = settings.MaxWindowTransparency
		s.Appearance.Scale = 1.25
		s.Appearance.HistoryDetailWidth = settings.MaxHistoryDetailWidth
		s.Privacy.KeepHistory = false
	})
	// Deliver the preview's notification after the other settings have applied.
	a.settingsChanged(before, paletteSaved)
	if appearance := a.prefs.Appearance; appearance.Scale != 1.25 || appearance.Palette != "#b25280" ||
		appearance.WindowTransparency != settings.MaxWindowTransparency || appearance.HistoryDetailWidth != settings.MaxHistoryDetailWidth {
		t.Fatalf("late preview notifications changed appearance to %+v", appearance)
	}
	if a.scale != 3 || a.prefs.Privacy.KeepHistory || a.keepHistory {
		t.Fatalf("late preview notifications reverted scale or privacy: scale index %d, keep history %v", a.scale, a.keepHistory)
	}
}

func TestTranslucentTheme(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/appearance")
	initialOverlay := a.settings.Get().Overlay
	alpha := func() uint8 {
		img := tt.Image()
		return img.RGBAAt(img.Bounds().Dx()-4, img.Bounds().Dy()-4).A
	}
	click(t, tt, "Translucent")
	saved := a.settings.Get()
	if saved.Appearance.Theme != settings.ThemeTransparent || saved.Overlay != initialOverlay {
		t.Fatalf("translucent: %+v, overlay: %+v", saved.Appearance, saved.Overlay)
	}
	usual := alpha()
	if usual == 255 {
		t.Fatal("the page outside the settings panel is opaque")
	}
	// How much shows through is in the settings file only.
	a.updateSettings(func(s *settings.Settings) { s.Appearance.WindowTransparency = settings.MaxWindowTransparency })
	frames(tt)
	if got := alpha(); got >= usual {
		t.Errorf("more transparency drew alpha %d, was %d", got, usual)
	}
	for _, theme := range []struct{ label, value string }{{"Light", settings.ThemeLight}, {"Dark", settings.ThemeDark}, {"Automatic", settings.ThemeSystem}} {
		click(t, tt, theme.label)
		if got := a.settings.Get().Appearance; got.Theme != theme.value || got.WindowTransparency != settings.MaxWindowTransparency {
			t.Errorf("%s saved %+v", theme.label, got)
		}
	}
}

// A custom colour changes the green and what follows it, nothing else, and
// serves as the green does: words on it and words in it stay readable.
func TestCustomColourChangesOnlyTheGreen(t *testing.T) {
	for r := range 9 {
		for g := range 9 {
			for b := range 9 {
				seed := fmt.Sprintf("#%02x%02x%02x", min(r*32, 255), min(g*32, 255), min(b*32, 255))
				for _, dark := range []bool{false, true} {
					k := paletteTokens(seed, dark)
					th := ui.Theme{Dark: dark}
					styleTheme(&th, seed)
					if *tok(&th) != *k {
						t.Fatalf("%s dark=%t: theme lost its custom color", seed, dark)
					}
					if contrastRatio(k.AccentInk, k.Bg) < 4.5 || contrastRatio(k.OnAccent, k.Accent) < 4.5 {
						t.Fatalf("%s dark=%t: unreadable accent", seed, dark)
					}
					plain, base := *k, paletteTokens("", dark)
					plain.Accent, plain.AccentHover, plain.AccentPressed, plain.OnAccent = base.Accent, base.AccentHover, base.AccentPressed, base.OnAccent
					plain.AccentInk, plain.Live, plain.AccentSoft = base.AccentInk, base.Live, base.AccentSoft
					if plain != *base {
						t.Fatalf("%s dark=%t: changed more than the green", seed, dark)
					}
				}
			}
		}
	}
}

func TestResetInvalidatesPreviewSaves(t *testing.T) {
	for _, reset := range []struct {
		name string
		fn   func(*app)
	}{
		{"resetLook", (*app).resetLook},
		{"resetSettings", (*app).resetSettings},
	} {
		for _, preview := range []string{"palette"} {
			t.Run(reset.name+"/"+preview, func(t *testing.T) {
				a, _, _ := newTestApp(t)
				a.paletteSavePending = true
				revision := a.paletteRevision.Add(1)
				reset.fn(a)
				if err := a.settings.Update(context.Background(), func(s *settings.Settings) {
					if a.paletteRevision.Load() == revision {
						s.Appearance.Palette = "#000001"
					}
				}); err != nil {
					t.Fatal(err)
				}
				if got := a.settings.Get().Appearance; got.Palette != settings.DefaultPalette || got.WindowTransparency != settings.DefaultWindowTransparency {
					t.Errorf("stale preview survived reset: %+v", got)
				}
				if a.prefs.Appearance.Palette != settings.DefaultPalette {
					t.Errorf("stale preview remains visible: color %v", a.prefs.Appearance.Palette)
				}
				if a.paletteSavePending {
					t.Error("reset left preview saves pending")
				}
			})
		}
	}
}

func TestPalettePreviewsUseMainSnapshotGate(t *testing.T) {
	// The test binary lists its own tests: running the go tool here would
	// build the package again and unpack a module cache under the tests' HOME.
	out, err := exec.Command(os.Args[0], "-test.list", "^TestSnapshotsPalettePreviews$").CombinedOutput()
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains("\n"+string(out), "\nTestSnapshotsPalettePreviews\n") {
		t.Errorf("palette previews are not selected by the main snapshot gate: %s", out)
	}
}

func TestSnapshotsPalettePreviews(t *testing.T) {
	runSnapshots(t, "VOXTNEW_SNAPSHOTS", func(t *testing.T, out string) {
		a, _, tt := newTestApp(t)
		a.updateSettings(func(s *settings.Settings) { s.General.Language = "zh-Hans" })
		a.navigate("/settings/appearance")
		tt.SetSize(820, 585)
		tt.SetScale(2)
		save := func(name string) {
			t.Helper()
			frames(tt)
			file, err := os.Create(filepath.Join(out, "appearance-"+name+".png"))
			if err != nil {
				t.Fatal(err)
			}
			err = png.Encode(file, tt.Image())
			closeErr := file.Close()
			if err != nil || closeErr != nil {
				t.Fatalf("save %s: encode %v, close %v", file.Name(), err, closeErr)
			}
		}
		a.colorEditorOpen = true
		for _, preview := range []struct{ mode, color string }{
			{settings.ThemeLight, "#ffc21a"},
			{settings.ThemeDark, "#ffc21a"},
			{settings.ThemeBlack, "#ffc21a"},
			{settings.ThemeTransparent, "#ffc21a"},
		} {
			a.updateSettings(func(s *settings.Settings) { s.Appearance.Theme, s.Appearance.Palette = preview.mode, preview.color })
			tt.SetDark(preview.mode != settings.ThemeLight)
			save(preview.mode)
			for _, color := range []string{"#1fae8c", "#e0458b", "#7a4fd6"} {
				a.updateSettings(func(s *settings.Settings) { s.Appearance.Palette = color })
				save(preview.mode + "-" + color[1:])
			}
		}
		a.colorEditorOpen = false
		save("collapsed")
		a.cardEditorOpen = true
		for _, mode := range []string{settings.ThemeLight, settings.ThemeDark, settings.ThemeBlack} {
			a.updateSettings(func(s *settings.Settings) {
				s.Appearance.Theme, s.Appearance.Palette, s.Appearance.CardTint = mode, "#ffc21a", "#2e8bea"
			})
			save(mode + "-blue-card")
		}
	})
}

func TestAppearanceFont(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 1600) // the fonts are under the preview
	a.navigate("/settings/appearance")
	frames(tt)

	if !hasExact(tt, "Reading font") || !hasExact(tt, "Sans") || !hasExact(tt, "Serif") || !hasExact(tt, "Mono") {
		t.Fatalf("Font segmented options missing: %q", tt.Texts())
	}

	// Start away from the fresh-install serif default so choosing Serif is a change.
	click(t, tt, "Sans")
	frames(tt)

	// Seed overlay & pill measurement caches plus open reading pages to verify invalidation & propagation.
	a.ov.textW = map[ovSized]ovMeasured{liveTextKey("stale", ""): {w: 100, h: 20}}
	a.ov.live.id, a.ov.live.w = "s1", 240
	a.ov.stream.h = 88
	a.mv.detail = &meetingDetail{id: "m1", meeting: store.Meeting{ID: "m1", Title: "Sync"}}
	a.rebuildMeetingDetail()

	click(t, tt, "Serif")
	frames(tt)
	if got := a.settings.Get().Appearance.Font; got != settings.FontSerif {
		t.Fatalf("saved font = %q, want %q", got, settings.FontSerif)
	}
	wantSerif := settings.ResolveFont(settings.FontSerif)
	if a.ov.textW != nil || a.ov.live.w != 0 || a.ov.stream.h != 0 {
		t.Fatalf("font change did not clear overlay caches: ov=%v/%d/%g", a.ov.textW, a.ov.live.w, a.ov.stream.h)
	}
	if got := a.currentSessionOverlayLayout().ReadingFont; got != wantSerif {
		t.Fatalf("overlay ReadingFont = %q, want %q", got, wantSerif)
	}

	if got := a.boxViewState().ReadingFont; got != wantSerif {
		t.Fatalf("rewrite box ReadingFont = %q, want %q", got, wantSerif)
	}
	if a.mv.detailView == nil || a.mv.detailView.ReadingFont != wantSerif {
		t.Fatalf("meeting detail ReadingFont = %+v, want %q", a.mv.detailView, wantSerif)
	}
	if got := a.notesPageModel(settingsFixtureNow).ReadingFont; got != wantSerif {
		t.Fatalf("notes ReadingFont = %q, want %q", got, wantSerif)
	}
	// Overlay theme chrome stays default sans (content-only scope).
	if got := overlayTheme(a.prefs.Appearance.Palette, a.prefs.Overlay.Dark).Font; got != "" {
		t.Fatalf("overlay theme font = %q, want empty (content-only)", got)
	}
	a.hist.list = []store.Entry{{ID: "h1", Kind: store.KindTranscribe, Result: "Hello world"}}
	a.histUI.sel = "h1"
	if hist := a.historyPageModel(settingsFixtureNow); hist.Detail == nil || hist.Detail.ReadingFont != wantSerif {
		t.Fatalf("history detail ReadingFont = %+v, want %q", hist.Detail, wantSerif)
	}
	if got := readingWeight(wantSerif, 500); got != 400 {
		t.Fatalf("readingWeight(serif, 500) = %d, want 400", got)
	}
	if got := readingWeight(settings.ResolveFont(settings.FontMono), 500); got != 500 {
		t.Fatalf("readingWeight(mono, 500) = %d, want 500", got)
	}
	if got := readingWeight("", 500); got != 500 {
		t.Fatalf("readingWeight(default, 500) = %d, want 500", got)
	}
	serifPage := transcriptpreview.Page(transcriptpreview.Update{HTML: "<p>hello</p>"}, 13, 0, "#111111", "#0000ee", "#ffffff", wantSerif, false)
	if !strings.Contains(serifPage, `--font:"Charter", "Songti SC", `) {
		t.Fatalf("transcriptpreview.Page did not recognize resolved serif stack %q", wantSerif)
	}
	monoResolved := settings.ResolveFont(settings.FontMono)
	monoPage := transcriptpreview.Page(transcriptpreview.Update{HTML: "<p>hello</p>"}, 13, 0, "#111111", "#0000ee", "#ffffff", monoResolved, false)
	if !strings.Contains(monoPage, `--font:ui-monospace, `) {
		t.Fatalf("transcriptpreview.Page did not recognize resolved mono stack %q", monoResolved)
	}

	click(t, tt, "Mono")
	frames(tt)
	if got := a.settings.Get().Appearance.Font; got != settings.FontMono {
		t.Fatalf("saved Mono font = %q, want %q", got, settings.FontMono)
	}
	if got := a.currentSessionOverlayLayout().ReadingFont; got != "monospace" {
		t.Fatalf("overlay Mono ReadingFont = %q, want monospace", got)
	}

	click(t, tt, "Sans")
	frames(tt)
	if got := a.settings.Get().Appearance.Font; got != settings.FontDefault {
		t.Fatalf("saved Sans font = %q, want empty", got)
	}

	// Reset look restores default font.
	click(t, tt, "Serif")
	frames(tt)
	a.resetLook()
	frames(tt)
	if got := a.settings.Get().Appearance.Font; got != settings.FontSerif {
		t.Fatalf("font after resetLook = %q, want %q", got, settings.FontSerif)
	}
}

// TestTurnFeatureOff: Settings → Appearance turns Notes off and on again. The
// page that is open under the settings goes too, and what else is off stays off.
func TestTurnFeatureOff(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400)
	a.updateSettings(func(s *settings.Settings) { s.Features.Hidden = []string{settings.HideMeetings} })
	a.navigate("/notes")
	a.navigate("/settings/appearance")
	scrollSettingsToText(tt, "Features in the sidebar")
	clickControl(t, tt, "Show selected features")
	clickControl(t, tt, "Enable or disable features")
	clickSwitch := func(want ...string) {
		t.Helper()
		clickSidebarSwitch(t, tt, "Notes")
		if got := a.settings.Get().Features.Hidden; !slices.Equal(got, want) {
			t.Fatalf("features.hidden %q, want %q", got, want)
		}
	}
	clickSwitch(settings.HideMeetings, settings.HideNotes)
	if a.router.Path() != "/home" || !a.settingsOpen {
		t.Errorf("after Notes went off: page %s, settings open %v", a.router.Path(), a.settingsOpen)
	}
	clickSwitch(settings.HideMeetings)
}

func TestThemeTextContrast(t *testing.T) {
	palettes := []string{"", "#ffff00", "#220066"}
	for _, row := range shareStudioPalette {
		palettes = append(palettes, row[:]...)
	}
	for _, palette := range palettes {
		for _, mode := range []string{"light", "dark", "black"} {
			th := ui.Theme{Dark: mode != "light"}
			styleThemeMode(&th, palette, mode == "black")
			k := tok(&th)
			check := func(ink, bg ui.Color) {
				t.Helper()
				if ratio := contrastRatio(ink.Over(bg), bg); ratio < 4.5 {
					t.Errorf("%s %q: %v on %v contrast %.2f", mode, palette, ink, bg, ratio)
				}
			}
			for _, bg := range []ui.Color{k.Bg, k.Sidebar.Over(k.Bg), k.Subtle.Over(k.Bg), k.PopWindow, k.Raised} {
				if th.Dark && (bg.R != bg.G || bg.G != bg.B) {
					t.Errorf("%s %q: tinted surface %v", mode, palette, bg)
				}
				for _, ink := range []ui.Color{th.Text, k.Text70, k.Text2, th.TextMuted} {
					check(ink, bg)
				}
			}
			if palette == "#FFC21A" && th.Accent != ui.Hex(palette) {
				t.Errorf("%s: yellow fill changed to %v", mode, th.Accent)
			}
			check(th.AccentText, th.Accent)
			check(th.AccentText, th.AccentHover)
			check(th.AccentText, th.AccentPressed)
			check(k.AccentInk, k.Bg)
			check(markSpans(k.Danger, ui.Span{}, "a", "a", 0)[0].Color, k.Danger)
		}
	}
}

func TestCardTintIndependentOfAccent(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/appearance")
	frames(tt)
	click(t, tt, "Accent colour")
	click(t, tt, "#FFC21A")
	click(t, tt, "Card tint")
	frames(tt)
	if a.colorEditorOpen || !a.cardEditorOpen || !hasExact(tt, "Reset color") || hasExact(tt, "Tints floating cards only") {
		t.Fatal("expected only the card tint picker to be open")
	}
	click(t, tt, "#2E8BEA")
	frames(tt)
	if ap := a.settings.Get().Appearance; ap.CardTint != "#2e8bea" || ap.Palette != "#ffc21a" {
		t.Fatalf("saved colours = %+v", ap)
	}
	if a.currentSessionOverlayLayout().CardTint != "#2e8bea" || a.taskPanelLook().CardTint != "#2e8bea" || a.boxViewState().CardTint != "#2e8bea" {
		t.Fatal("card tint did not reach every floating card")
	}
	for _, look := range cardLooks {
		base := tok(overlayThemeMode("#ffc21a", look.dark, look.black))
		for _, row := range shareStudioPalette {
			for _, tint := range row {
				k := tok(sessionCardTheme("#ffc21a", tint, look.dark, look.black, false))
				if k.Bg != base.Bg || k.Sidebar != base.Sidebar || k.Text != base.Text || k.Accent != base.Accent {
					t.Fatalf("%s %s: card tint changed the window, text or accent", look.name, tint)
				}
				if tint == "#2E8BEA" && k.Pop.B <= k.Pop.R {
					t.Fatalf("%s: blue card tint missing", look.name)
				}
				if contrastRatio(k.AccentInk, popAt(k, 1)) < 4.5 || contrastRatio(k.Text.Over(k.Pop), k.Pop) < 4.5 {
					t.Fatalf("%s %s: unreadable card", look.name, tint)
				}
			}
		}
	}
	click(t, tt, "Reset color")
	frames(tt)
	if ap := a.settings.Get().Appearance; ap.CardTint != "" || ap.Palette != "#ffc21a" {
		t.Fatalf("clearing tint changed the accent: %+v", ap)
	}
}

// countedSaves counts the settings saves that have been written.
type countedSaves struct {
	settings.Service
	done chan struct{}
}

func (s countedSaves) Update(ctx context.Context, edit func(*settings.Settings)) error {
	defer func() { s.done <- struct{}{} }()
	return s.Service.Update(ctx, edit)
}

// Two edits of one setting in one event are saved in the order made, as
// with the app's window, where each save runs in the background.
func TestSettingsSavesKeepTheirOrder(t *testing.T) {
	a, _, _ := newTestApp(t)
	saves := countedSaves{a.settings, make(chan struct{}, 3)}
	a.settings = saves
	a.win = new(mygo.Window) // stands in for the window: saves go to goroutines
	t.Cleanup(func() { a.win = nil })
	for range 20 {
		a.setTheme(settings.ThemeDark)
		a.setTheme(settings.ThemeLight)
		<-saves.done
		<-saves.done
		if got := saves.Get().Appearance.Theme; got != settings.ThemeLight {
			t.Fatalf("saved %q, want the last choice", got)
		}
		a.setTheme(settings.ThemeSystem)
		<-saves.done
	}
}

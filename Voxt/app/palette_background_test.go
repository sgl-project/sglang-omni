package main

import (
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestCustomBackgroundKeepsTextAndLineContrast(t *testing.T) {
	backgrounds := []string{"#000000", "#ffffff", "#777777", "#808080", "#123456", "#eaf5f1", "#ff00ff"}
	for _, background := range backgrounds {
		for _, mode := range []struct {
			name        string
			dark, black bool
		}{{"light", false, false}, {"dark", true, false}, {"black", true, true}} {
			t.Run(background+"/"+mode.name, func(t *testing.T) {
				k := paletteTokensFor("#b25280", background, mode.dark, mode.black)
				if k.Bg != ui.Hex(background) {
					t.Fatalf("background = %v, want %s", k.Bg, background)
				}
				for name, foreground := range map[string]ui.Color{
					"body": k.Text, "secondary": k.Text70, "description": k.Text2,
					"footnote": k.Text3, "accent link": k.AccentInk,
				} {
					if got := contrastRatio(foreground.Over(k.Bg), k.Bg); got < 4.5 {
						t.Errorf("%s contrast = %.2f, want at least 4.5 (%v on %v)", name, got, foreground, k.Bg)
					}
				}
				for name, line := range map[string]ui.Color{
					"row line": k.Line, "popup line": k.PopLine, "subtle line": k.SubtleLine,
				} {
					if got := contrastRatio(line.Over(k.Bg), k.Bg); got < 3 {
						t.Errorf("%s contrast = %.2f, want at least 3", name, got)
					}
				}
				if got := contrastRatio(k.OnAccent, k.Accent); got < 4.5 {
					t.Errorf("text on accent contrast = %.2f, want at least 4.5", got)
				}

				theme := ui.Theme{Dark: mode.dark}
				styleThemeColors(&theme, "#b25280", background, mode.black)
				if got := tok(&theme); *got != *k {
					t.Errorf("card/window theme round trip lost the custom palette: %+v != %+v", got, k)
				}
			})
		}
	}
}

func TestCustomBackgroundChangesOnlyCustomPalettes(t *testing.T) {
	for _, mode := range []struct{ dark, black bool }{{false, false}, {true, false}, {true, true}} {
		if got, want := paletteTokensFor("", "", mode.dark, mode.black), paletteTokensMode("", mode.dark, mode.black); *got != *want {
			t.Errorf("the built-in palette changed: dark=%v black=%v", mode.dark, mode.black)
		}
		if got := paletteTokensFor("", "#123456", mode.dark, mode.black); got.Bg != ui.Hex("#123456") {
			t.Errorf("a default accent could not use a custom background: %v", got.Bg)
		}
	}
}

func TestPalettePresetAppliesBackgroundAndAccent(t *testing.T) {
	previous := showSystemColorPanel
	t.Cleanup(func() { showSystemColorPanel = previous })
	showSystemColorPanel = func(ui.Color, func(ui.Color)) bool { return false }

	a, _, tt := newTestApp(t)
	a.navigate("/settings/appearance")
	frames(tt)
	row, ok := tt.Find("Accent colour")
	if !ok {
		t.Fatal("the colour row is missing")
	}
	tt.ClickAt(row.X+row.W-12, row.Y+row.H/2)
	frames(tt)
	click(t, tt, "Midnight")
	if got := a.settings.Get().Appearance; got.Background != "#101817" || got.Palette != "#2bcfac" {
		t.Fatalf("the recommended pair was not applied together: %+v", got)
	}
	click(t, tt, "Classic")
	if got := a.settings.Get().Appearance; got.Background != "" || got.Palette != settings.DefaultPalette {
		t.Fatalf("the default preset did not restore the built-in theme: %+v", got)
	}
}

func TestBackgroundColourEditorAndSearch(t *testing.T) {
	previous := showSystemColorPanel
	t.Cleanup(func() { showSystemColorPanel = previous })
	showSystemColorPanel = func(ui.Color, func(ui.Color)) bool { return false }

	a, _, tt := newTestApp(t)
	a.navigate("/settings/appearance")
	frames(tt)
	row, ok := tt.Find("Accent colour")
	if !ok {
		t.Fatal("the colour row is missing")
	}
	tt.ClickAt(row.X+row.W-12, row.Y+row.H/2)
	frames(tt)
	click(t, tt, "Background colour")
	click(t, tt, "Hex")
	tt.Key(ui.Cmd, ui.KeyA)
	tt.Type("#123456")
	frames(tt)
	if got := a.settings.Get().Appearance.Background; got != "#123456" {
		t.Fatalf("the custom background was saved as %q", got)
	}
	for _, query := range []string{"background", "preset"} {
		a.settingsForm.search = query
		frames(tt)
		if !hasExact(tt, "Accent colour") {
			t.Errorf("settings search %q does not find the palette controls: %q", query, tt.Texts())
		}
	}
}

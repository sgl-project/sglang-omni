package main

import (
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func mainThemeForTest(t *testing.T, systemDark bool, theme, palette, readingFont string) ui.Theme {
	t.Helper()
	var got ui.Theme
	tt := ui.NewTester(func(c *ui.Context) {
		applyTheme(c, theme, 1, palette, readingFont)
		got = *c.Theme()
	}, 100, 100)
	tt.SetDark(systemDark)
	frames(tt)
	return got
}

func TestMainInterfaceFollowsReadingFont(t *testing.T) {
	for _, tc := range []struct {
		name string
		font string
		want string
	}{
		{"serif", settings.FontSerif, "Charter, Songti SC"},
		{"mono", settings.FontMono, "monospace"},
		{"sans", settings.FontDefault, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			resolved := settings.ResolveFont(tc.font)
			got := mainThemeForTest(t, false, settings.ThemeSystem, "", resolved)
			if got.Font != tc.want {
				t.Fatalf("main window font = %q, want %q", got.Font, tc.want)
			}
		})
	}
}

func TestMainWindowReceivesReadingFont(t *testing.T) {
	a, _, _ := newTestApp(t)
	var got string
	tt := ui.NewTester(func(c *ui.Context) {
		a.view(c)
		got = c.Theme().Font
	}, windowWidth, windowHeight)
	frames(tt)
	if want := settings.ResolveFont(settings.FontSerif); got != want {
		t.Fatalf("fresh main window font = %q, want %q", got, want)
	}
	for _, tc := range []struct{ setting, want string }{
		{settings.FontDefault, ""},
		{settings.FontMono, "monospace"},
		{settings.FontSerif, "Charter, Songti SC"},
	} {
		a.updateSettings(func(s *settings.Settings) { s.Appearance.Font = tc.setting })
		frames(tt)
		if got != tc.want {
			t.Fatalf("font %q reached main window as %q, want %q", tc.setting, got, tc.want)
		}
	}
}

func TestPureBlackThemeIsNeutralAndDark(t *testing.T) {
	for _, systemDark := range []bool{false, true} {
		got := mainThemeForTest(t, systemDark, settings.ThemeBlack, "", "")
		if !got.Dark || got.Background != ui.Hex("#000000") {
			t.Fatalf("system dark %v: pure black theme = dark %v, background %v", systemDark, got.Dark, got.Background)
		}
		k := tok(&got)
		for name, color := range map[string]ui.Color{
			"window": got.Background, "sidebar": k.Sidebar, "raised card": k.Raised, "ink": k.ink,
		} {
			if color.R != color.G || color.G != color.B {
				t.Errorf("system dark %v: %s has a colour cast: %v", systemDark, name, color)
			}
		}
		if k.PopWindow.R != k.PopWindow.G || k.PopWindow.G != k.PopWindow.B {
			t.Errorf("popover background is not neutral: %v", k.PopWindow)
		}
		if got.Accent != paletteTokens("", true).Accent {
			t.Errorf("pure black changed the existing accent: %v", got.Accent)
		}
	}
}

func TestPureBlackThemeIsSelectable(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/appearance")
	click(t, tt, "Pure black")
	if got := a.settings.Get().Appearance.Theme; got != settings.ThemeBlack {
		t.Fatalf("Pure black saved theme %q", got)
	}
	a.settingsOpen = false
	frames(tt)
	got := tt.Image().RGBAAt(windowWidth-4, windowHeight-4)
	want := ui.Hex("#000000")
	if got.R != want.R || got.G != want.G || got.B != want.B {
		t.Fatalf("pure black window background = %v, want %v", got, want)
	}
}

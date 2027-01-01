package main

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestSGLiveBarLook: size, colours and font take effect on the next open.
func TestSGLiveBarLook(t *testing.T) {
	b := newBarApp(t, "")
	ink := paletteTokensMode("#e0559a", true, false).AccentInk
	for i, test := range []struct{ theme, palette, font, want string }{
		{settings.ThemeLight, settings.DefaultPalette, settings.FontSerif, "--bar-theme light --bar-font serif"},
		{settings.ThemeDark, "#e0559a", settings.FontMono, fmt.Sprintf("--bar-theme dark --bar-font mono --bar-color #%02x%02x%02x", ink.R, ink.G, ink.B)},
		{settings.ThemeBlack, settings.DefaultPalette, settings.FontDefault, "--bar-theme black --bar-font system"},
	} {
		look := &b.prefs.Appearance
		look.Theme, look.Palette, look.Font = test.theme, test.palette, test.font
		b.press()
		args := b.run(i + 1).Args
		if line := strings.Join(args, " "); !strings.HasSuffix(line, test.want) {
			t.Errorf("%s: arguments %s, want %s", test.theme, line, test.want)
		}
		b.phase(sgliveOpen)
		large := i == 1
		if slices.Contains(args, "--large-bar") != large || b.sgliveSettingsModel().LargeBar != large {
			t.Fatalf("run %d: want large bar %t", i, large)
		}
		if i < 2 {
			b.setSGLiveLargeBar(!large)
			if b.settings.Get().Features.SGLive.LargeBar == large || b.sgliveNow().Phase != sgliveOpen {
				t.Fatal("changing the bar size must save the choice and leave this session open")
			}
		}
		b.closeSGLive()
	}
	b.quit()
	b.noneLeft()
}

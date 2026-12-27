package main

import (
	"fmt"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestSGLiveBarLook: the bar opens in the colours and the font of Settings > Appearance.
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
		if args := strings.Join(b.run(i+1).Args, " "); !strings.HasSuffix(args, test.want) {
			t.Errorf("%s: arguments %s, want %s", test.theme, args, test.want)
		}
		b.phase(sgliveOpen)
		b.closeSGLive()
	}
	b.quit()
	b.noneLeft()
}

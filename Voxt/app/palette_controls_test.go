package main

import (
	"testing"

	"github.com/egoist/mygo/ui"
)

func TestAccentControlRules(t *testing.T) {
	for _, mode := range []struct {
		name        string
		dark, black bool
	}{{"light", false, false}, {"dark", true, false}, {"black", true, true}} {
		t.Run(mode.name, func(t *testing.T) {
			theme := ui.LightTheme()
			if mode.dark {
				theme = ui.DarkTheme()
			}
			styleThemeMode(theme, "#b25280", mode.black)
			k := paletteTokensMode("#b25280", mode.dark, mode.black)
			on, off := true, false
			for _, control := range []struct {
				name  string
				build func(*ui.Context) ui.Element
				want  ui.Color
			}{
				{"primary button", func(c *ui.Context) ui.Element { return primaryButton(c, "Primary") }, k.Accent},
				{"on switch", func(c *ui.Context) ui.Element { return toggle(c, &on) }, k.Accent},
				{"off switch", func(c *ui.Context) ui.Element { return toggle(c, &off) }, k.Ink(.16).Over(k.Bg)},
				{"on checkbox", func(c *ui.Context) ui.Element { return checkbox(c, &on, "Check") }, k.Accent},
				{"link", func(c *ui.Context) ui.Element { return ui.Link(c, "Link", "https://example.com") }, k.Accent},
				{"progress", func(c *ui.Context) ui.Element { return ui.Progress(c, 0.65) }, k.Accent},
			} {
				t.Run(control.name, func(t *testing.T) {
					img := ui.Render(func(c *ui.Context) {
						c.SetTheme(theme)
						ui.Column(c).Fill().Background(k.Bg).Padding(10).Children(func() { control.build(c) })
					}, 240, 90, 1)
					if !imageHasColor(img, rgbaOf(control.want)) {
						t.Errorf("%s does not paint its expected palette colour %v", control.name, control.want)
					}
				})
			}
		})
	}
}

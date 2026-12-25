package main

import (
	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
)

// insertFlashContent is the light over the text that was inserted.
func insertFlashContent(palette string, dark bool) mygo.Content {
	return ui.View(func(c *ui.Context) {
		c.SetTheme(overlayTheme(palette, dark))
		defer c.Root().Background(ui.Transparent)
		ui.Box(c).Fill().Radius(4).Background(tok(c.Theme()).Accent.Alpha(.22))
	})
}

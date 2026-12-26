package main

import "github.com/egoist/mygo/ui"

func sessionTextCard(c *ui.Context, transcript bool) ui.Element {
	return fillCard(c).Background(sessionTextBackground(c.Theme(), transcript))
}

// The native card and its embedded Markdown page must use the same fill.
func sessionTextBackground(t *ui.Theme, transcript bool) ui.Color {
	if transcript {
		return tok(t).Subtle.Over(tok(t).Bg)
	}
	return tok(t).Subtle.Over(tok(t).Bg)
}

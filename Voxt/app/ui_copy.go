package main

// Copy says that it copied where it was clicked: its icon, or its word,
// turns into a green tick for copyMark and back. No toast.

import (
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

// justCopied runs act as b, a Copy, is clicked, and says whether that was
// just now.
func justCopied(c *ui.Context, b ui.Element, act func()) bool {
	at := ui.Local(b, "copied", func() time.Time { return time.Time{} })
	if b.Clicked() {
		*at = c.Now()
		act()
	}
	left := copyMark - c.Now().Sub(*at)
	if at.IsZero() || left <= 0 {
		return false
	}
	c.After(left)
	return true
}

// copyGlyph turns what build draws, in b, into a tick size DIPs large while
// done.
func copyGlyph(c *ui.Context, b ui.Element, size float32, done bool, build func()) {
	target := float32(0)
	if done {
		target = 1
	}
	in := b.AnimateTo("tick", target, arrive(motionQuick))
	small := func(shown float32) float32 {
		if c.Preferences().ReduceMotion {
			return 1
		}
		return .6 + .4*shown
	}
	if in < 1 {
		ui.Row(c.Key("copy")).AlignItems(ui.Center).Opacity(1-in).Scale(small(1-in), small(1-in)).Children(build)
	}
	if in > 0 {
		ui.Box(c.Key("tick")).Absolute().Left(0).Right(0).Top(0).Bottom(0).Center().Opacity(in).Scale(small(in), small(in)).Children(func() {
			ui.Icon(c, icons.LineCheck.Linear).Size(size, size).TextColor(tok(c.Theme()).AccentInk)
		})
	}
	if in == 1 { // the tick alone: the button keeps its size
		ui.Row(c.Key("copy")).AlignItems(ui.Center).Invisible().Children(build)
	}
}

// copyIconButton is iconButtonSized for Copy; label names it.
func copyIconButton(c *ui.Context, label string, size, glyph float32, act func()) ui.Element {
	t := c.Theme()
	b := iconFace(c, label, size)
	done := justCopied(c, b, act)
	if done {
		b.Label(i18n.T("Copied"))
	}
	return b.Children(func() {
		copyGlyph(c, b, px(t, glyph), done, func() {
			ui.Icon(c, icons.LineCopy.Linear).Size(px(t, glyph), px(t, glyph)).TextColor(iconInk(t, b))
		})
	})
}

// copyWordButton is b, a button without its label yet, as a Copy in a word.
func copyWordButton(c *ui.Context, b ui.Element, act func()) ui.Element {
	t := c.Theme()
	done := justCopied(c, b, act)
	if done {
		b.Label(i18n.T("Copied"))
	}
	return b.Children(func() {
		copyGlyph(c, b, px(t, 14), done, func() { ui.Text(c, i18n.T("Copy")).SingleLine() })
	})
}

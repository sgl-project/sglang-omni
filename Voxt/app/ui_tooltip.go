package main

import (
	"runtime"
	"strings"
	"time"

	"github.com/egoist/mygo/ui"
)

// A button's tooltip is what it does, as a verb: sentence case, no full
// stop, five words at most. Its shortcut follows, fainter, after keyGap.
// Words on a button need none; what it leads to goes in a menu's hint line.
const keyGap = "\u2003"

// withKeys is a tooltip's name with its shortcut, alone when it has none.
func withKeys(name, keys string) string {
	if keys == "" {
		return name
	}
	return name + keyGap + keys
}

// commandKey is ⌘ and a key as tooltips write it.
func commandKey(key string) string {
	if runtime.GOOS == "windows" {
		return "Ctrl " + key
	}
	return "⌘ " + key
}

// tooltip shows tip (withKeys) by e; nothing for "".
func tooltip(c *ui.Context, e ui.Element, tip string) ui.Element {
	name, keys, ok := strings.Cut(tip, keyGap)
	if !ok {
		return e.Tooltip(tip)
	}
	e.Description(keys)
	t := c.Theme()
	fill, ink := t.Inverse, t.InverseText
	if fill == ui.Transparent {
		fill = t.Text
	}
	if ink == ui.Transparent {
		ink = t.Background
	}
	ui.TooltipBase(c, e, func(box ui.Element) { // MyGo's look (Element.Tooltip)
		box.Padding(t.Space(1.25), t.Space(2)).Radius(t.Space(1.25)).Background(fill).FontSize(t.FontSize-1).
			Shadow(0, 2, 8, 0, ui.RGBA(0, 0, 0, .2)).AttachTo(e, ui.AnchorTop, ui.AnchorBottom).Margin(0, 0, t.Space(1.5), 0).
			Transition(ui.ElementTransition{Duration: 120 * time.Millisecond, Enter: &ui.Motion{}})
		box.Children(func() {
			ui.RichText(c, ui.Span{Text: name + keyGap, Color: ink}, ui.Span{Text: keys, Color: ink.Alpha(.6)}).SingleLine()
		})
	})
	return e
}

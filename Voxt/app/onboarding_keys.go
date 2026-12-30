package main

// The setup guide's keyboard (onboarding_steps.go's try steps): the two
// bottom rows of a Mac keyboard with the shortcut's keys lit, so that
// "Right ⌥" names a key one can find (#3644: a user could not tell which
// physical key the guide meant).

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// keyboardKey is a key of the drawing: its id, its top symbol (or single
// legend), its optional small English name below (like a MacBook keycap),
// and its width in key units.
type keyboardKey struct {
	id, legend, name string
	units            float32
}

// keyboardRows are the drawing's rows, the shift row over the bottom one,
// as wide as each other (14.6 units); the keys between the two shifts and
// the arrows' place have no legend. Modifier keys show both their symbol
// and English name because Mac keyboards vary by region (e.g. US Shift has
// "shift" without ⇧) and external keyboards often omit macOS symbols.
var keyboardRows = [][]keyboardKey{
	{{"shift-left", "⇧", "shift", 2.3}, {"", "", "", 1}, {"", "", "", 1}, {"", "", "", 1}, {"", "", "", 1}, {"", "", "", 1}, {"", "", "", 1}, {"", "", "", 1}, {"", "", "", 1}, {"", "", "", 1}, {"", "", "", 1}, {"shift-right", "⇧", "shift", 2.3}},
	{{"fn", "fn", "", 1}, {"control-left", "⌃", "control", 1}, {"option-left", "⌥", "option", 1}, {"command-left", "⌘", "command", 1.25}, {"space", "", "", 5.1}, {"command-right", "⌘", "command", 1.25}, {"option-right", "⌥", "option", 1}, {"", "", "", 3}},
}

// obKeyboard draws where keys' keys are on a Mac keyboard; nothing for a
// mouse button or keys it cannot read. A key off the two rows (a letter)
// follows the drawing as a keycap of its own.
func obKeyboard(c *ui.Context, state onboardingKeyboardViewState) {
	if !state.Visible {
		return
	}
	t := c.Theme()
	k := tok(t)
	unit, gap := px(t, 29), px(t, 3)
	cap := func(legend, name string, w float32, on bool) {
		b := ui.Box(c).Size(w, unit).Shrink(0).Radius(px(t, 4)).Border(hairline, k.PopLine)
		if legend == "" || name == "" {
			b.Center()
		}
		if name != "" {
			b.Tooltip(name)
		}
		col := k.Text70
		if on {
			b.Background(k.Accent).Border(1, k.Accent)
			col = k.OnAccent
		}
		b.Children(func() {
			if legend != "" && name != "" {
				padX := px(t, 2)
				nameAlign := ui.Center
				if name == "shift" {
					padX = px(t, 4)
					nameAlign = ui.End
				}
				ui.Column(c).Size(w, unit).Padding(px(t, 2.5), padX).Children(func() {
					ui.Text(c, legend).FontSize(px(t, 9.5)).LineHeight(1).TextColor(col).SingleLine().AlignSelf(ui.End)
					ui.Box(c).Grow(1)
					ui.Text(c, name).FontSize(px(t, 7)).LineHeight(1).TextColor(col).SingleLine().AlignSelf(nameAlign)
				})
			} else if legend != "" {
				ui.Text(c, legend).FontSize(px(t, fsMicro)).TextColor(col).SingleLine()
			}
		})
	}
	ui.Row(c.Key("ob-keyboard")).Gap(px(t, sp3)).AlignItems(ui.End).Wrap().Label(i18n.T("The shortcut's keys, lit on a Mac keyboard")).Children(func() {
		ui.Column(c).Gap(gap).Shrink(0).Children(func() {
			for _, row := range keyboardRows {
				ui.Row(c).Gap(gap).Children(func() {
					for _, key := range row {
						cap(key.legend, key.name, unit*key.units+gap*(key.units-1), key.id != "" && state.LitKeys[key.id])
					}
				})
			}
		})
		if state.ExtraKey != "" {
			cap(state.ExtraKey, "", max(unit, px(t, float32(8*len(state.ExtraKey)+12))), true)
		}
	})
}

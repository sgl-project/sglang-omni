package main

import "github.com/egoist/mygo/ui"

// The Return keys that send from a card, the same on the Rewrite card and
// the task card. enterSends is off while a recording must not end on Return
// (Settings › Shortcuts).

// returnKeySends says whether a key in a card's text field sends.
func returnKeySends(key ui.TextKey, enterSends bool) bool {
	return key.Key == ui.KeyEnter && (key.Mods == ui.Cmd || key.Mods == ui.Ctrl || key.Mods == 0 && enterSends)
}

// returnPressed is the same keys while the keyboard is in the card and not
// in a text field.
func returnPressed(c *ui.Context, enterSends bool) bool {
	return enterSends && c.Shortcut(0, ui.KeyEnter) || c.Shortcut(ui.Cmd, ui.KeyEnter) || c.Shortcut(ui.Ctrl, ui.KeyEnter)
}

package main

// The key button: it shows a shortcut, and a click records another in its
// place. A key another feature has is not taken: the button says whose it is
// and keeps listening. Escape leaves, Delete clears. The keys come from the
// helper, or from the window where the helper cannot hear them
// (key_recorder_controller.go).

import (
	"strings"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

// uiKeyNames are the window's keys in internal/hotkey's grammar.
var uiKeyNames = map[ui.Key]string{
	ui.KeyA: "A", ui.KeyB: "B", ui.KeyC: "C", ui.KeyD: "D", ui.KeyE: "E", ui.KeyF: "F", ui.KeyG: "G",
	ui.KeyH: "H", ui.KeyI: "I", ui.KeyJ: "J", ui.KeyK: "K", ui.KeyL: "L", ui.KeyM: "M", ui.KeyN: "N",
	ui.KeyO: "O", ui.KeyP: "P", ui.KeyQ: "Q", ui.KeyR: "R", ui.KeyS: "S", ui.KeyT: "T", ui.KeyU: "U",
	ui.KeyV: "V", ui.KeyW: "W", ui.KeyX: "X", ui.KeyY: "Y", ui.KeyZ: "Z",
	ui.Key0: "0", ui.Key1: "1", ui.Key2: "2", ui.Key3: "3", ui.Key4: "4",
	ui.Key5: "5", ui.Key6: "6", ui.Key7: "7", ui.Key8: "8", ui.Key9: "9",
	ui.KeyF1: "F1", ui.KeyF2: "F2", ui.KeyF3: "F3", ui.KeyF4: "F4", ui.KeyF5: "F5", ui.KeyF6: "F6",
	ui.KeyF7: "F7", ui.KeyF8: "F8", ui.KeyF9: "F9", ui.KeyF10: "F10", ui.KeyF11: "F11", ui.KeyF12: "F12",
	ui.KeyEnter: "Return", ui.KeyEscape: "Escape", ui.KeyBackspace: "Delete", ui.KeyTab: "Tab",
	ui.KeySpace: "Space", ui.KeyDelete: "ForwardDelete", ui.KeyHome: "Home", ui.KeyEnd: "End",
	ui.KeyPageUp: "PageUp", ui.KeyPageDown: "PageDown",
	ui.KeyLeft: "Left", ui.KeyRight: "Right", ui.KeyUp: "Up", ui.KeyDown: "Down",
	ui.KeyMinus: "-", ui.KeyEqual: "=", ui.KeyComma: ",", ui.KeyPeriod: ".", ui.KeySlash: "/",
	ui.KeySemicolon: ";", ui.KeyQuote: "'", ui.KeyBracketLeft: "[", ui.KeyBracketRight: "]",
	ui.KeyBackslash: "\\", ui.KeyBackquote: "`",
}

// windowShortcut is a binding in the main window, never a global hotkey.
type windowShortcut struct {
	mods ui.Modifiers
	key  ui.Key
}

var windowModifiers = []struct {
	mod  ui.Modifiers
	name string
}{{ui.Ctrl, "Control"}, {ui.Alt, "Option"}, {ui.Shift, "Shift"}, {ui.Super, "Command"}}

// Keep the window's navigation, menu and search shortcuts available.
func (s windowShortcut) reserved() bool {
	if s.mods == ui.Cmd {
		switch s.key {
		case ui.KeyK, ui.KeyComma, ui.KeyF, ui.KeyBracketLeft, ui.KeyBracketRight, ui.KeyQ, ui.KeyW:
			return true
		}
		return s.key >= ui.Key1 && s.key <= ui.Key5
	}
	return s.mods == ui.Cmd|ui.Shift && (s.key == ui.KeyL || s.key == ui.KeyZ) ||
		s.mods == ui.Super|ui.Ctrl && s.key == ui.KeyF ||
		s.mods == ui.Super|ui.Alt && s.key == ui.KeyH
}

// windowShortcutFor reverses pressedKeys for canonical keyboard chords.
func windowShortcutFor(keys string) windowShortcut {
	var mods ui.Modifiers
	for _, m := range windowModifiers {
		if rest, ok := strings.CutPrefix(keys, m.name+"+"); ok {
			keys = rest
			mods |= m.mod
		}
	}
	if mods&(ui.Cmd|ui.Ctrl) != 0 {
		for key, name := range uiKeyNames {
			if keys == name {
				return windowShortcut{mods, key}
			}
		}
	}
	return windowShortcut{}
}

// pressedKeys are the keys of a key press in the grammar's spelling
// ("Control+Option+Space"), false for a key the grammar has no name for.
// The key is where it sits on the keyboard, as the helper matches it.
func pressedKeys(ev ui.InputEvent) (string, bool) {
	k := ev.PhysicalKey
	if k == ui.KeyUnknown {
		k = ev.Key
	}
	name, ok := uiKeyNames[k]
	if !ok {
		return "", false
	}
	var parts []string
	for _, m := range windowModifiers {
		if ev.Mods&m.mod != 0 {
			parts = append(parts, m.name)
		}
	}
	return strings.Join(append(parts, name), "+"), true
}

// shake is the refused button's, once.
var shake = []ui.Keyframe{{}, {At: 75 * time.Millisecond, Value: -3}, {At: 225 * time.Millisecond, Value: 3}, {At: 300 * time.Millisecond}}

func keyButton(c *ui.Context, state keyButtonViewState, actions keyActions) ui.Element {
	t := c.Theme()
	k := tok(t)
	b := ui.ButtonBase(c.Key("key-"+state.ID)).MinWidth(px(t, 90)).Height(px(t, 22)).Padding(0, px(t, 10)).Radius(px(t, radiusControl)).
		Center().Shrink(0).Label(state.Label + " " + state.Text)
	color := k.Text
	switch {
	case state.Refused:
		color = k.Warning
		b.Border(2, k.Warning)
		if !state.Still {
			b.Translate(b.Keyframes(state.Press, shake), 0)
		}
	case state.Listening:
		color = k.AccentInk
		b.Border(2, k.Accent)
	default:
		b.Border(hairline, k.Ink(.12)).Background(k.Fill).Tooltip(i18n.T("Click to change"))
		if b.Hovered() {
			b.Background(k.Pressed)
		}
	}
	b.Children(func() { ui.Text(c, state.Text).FontSize(px(t, 12)).TextColor(color).SingleLine() })
	if settingsSearchIndexing {
		return b
	}
	if !state.Listening {
		if b.Clicked() {
			actions.recordKeys(state.ID)
		}
		return b
	}
	actions.keysShown()
	if !b.Focused() {
		b.Focus()
	}
	b.HandleInput(func(event ui.InputEvent) bool {
		switch event.Kind {
		case ui.InputText, ui.InputCompose, ui.InputCommand:
			return true // no menu's ⌘C, no letter: every key is the recorder's
		case ui.InputKeyDown:
			if state.Window && !event.Repeat {
				actions.pressKeys(pressedKeys(event))
			}
			return true
		}
		return false
	})
	if b.Clicked() || b.PressedOutside() {
		actions.stopKeys()
	}
	return b
}

// keyNotice says on a feature's page that no key starts it, with the
// button to choose one.
func keyNotice(c *ui.Context, state *keyNoticeViewState, actions keyActions) {
	if state == nil {
		return
	}
	t := c.Theme()
	k := tok(t)
	ui.Row(c.Key("key-notice")).Gap(px(t, sp2)).AlignItems(ui.Center).Shrink(0).Padding(px(t, 7), px(t, 8), px(t, 7), px(t, 10)).
		Radius(px(t, 8)).Background(k.Ink(.05)).Role(ui.RoleStatus).Children(func() {
		ui.Icon(c, icons.InfoCircle.Linear).Size(px(t, 16), px(t, 16)).TextColor(k.Warning).Shrink(0)
		ui.Text(c, state.Text).FontSize(px(t, 12)).Grow(1).MinWidth(0)
		keyButton(c, state.Key, actions)
	})
}

func problemLines(c *ui.Context, problems []string) {
	for _, problem := range problems {
		warnLine(c, problem)
	}
}

func warnLine(c *ui.Context, text string) {
	t := c.Theme()
	colors := tok(t)
	ui.Row(c).Gap(px(t, 4)).AlignItems(ui.Start).Children(func() {
		ui.Icon(c, icons.DangerTriangle.Linear).Size(px(t, 14), px(t, 14)).TextColor(colors.Warning).Shrink(0).Margin(px(t, 1), 0, 0, 0)
		ui.Text(c, text).FontSize(px(t, fsCaption)).TextColor(colors.Warning).Grow(1).MinWidth(0)
	})
}

func shortcutTrigger(c *ui.Context, selected *int) ui.Element {
	tips := []string{
		i18n.T("Press to start, press again to stop."),
		i18n.T("Press twice quickly to start; once more to stop."),
		i18n.T("Record while you hold the keys; release to stop."),
	}
	return segmentedSome(c, selected, []string{i18n.T("Tap"), i18n.T("Double tap"), i18n.T("Long press")}, nil, tips)
}

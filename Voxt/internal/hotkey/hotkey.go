// Package hotkey is the shortcuts' model on the Go side: the grammar of
// settings.Hotkey.Keys, the bindings sent to the helper's event tap
// (hotkey.configure) and the Carbon fallback without Accessibility, the
// checks the feature pages show (duplicates, conflicts, system
// shortcuts), and the routing of a hotkey.event to a session action. The
// helper judges taps, double taps and long presses; what they do is
// decided here. Pure Go, tested on Linux.
//
// Grammar: parts joined by "+", modifiers first, at most one key last.
// Modifiers are Fn, Control, Option, Shift and Command, each optionally
// sided: LeftShift, RightCommand… ("Right Command" with a space is read
// too). Keys: A–Z, 0–9, F1–F20, Space, Return, Tab, Escape, Delete,
// ForwardDelete, Home, End, PageUp, PageDown, Left, Right, Up, Down and
// the punctuation keys - = [ ] ; ' , . / \ `. A mouse button is a key
// too: Mouse3 (the middle button) to Mouse32, counted from 1 (Mouse1 and
// Mouse2, the left and right buttons, cannot be shortcuts). Examples:
// "Fn", "Fn+Shift", "RightCommand", "Control+Command+V", "Option+Space",
// "Mouse4", "Option+Mouse3".
//
// Imports: settings, helper/proto.
package hotkey

import (
	"errors"
	"fmt"
	"runtime"
	"slices"
	"strconv"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// Chord is a parsed settings.Hotkey.Keys: modifier families (proto.Mod*)
// with their sides (proto.Side*), and an optional key.
type Chord struct {
	Mods map[string]string
	// Key is the key's name in the grammar ("V", "Space", "Mouse4"), ""
	// for a modifier-only chord; Code its macOS virtual key code (kVK_*),
	// or a mouse button's number in macOS's events (from 0: Mouse4 is 3).
	Key  string
	Code int
}

// Errors of Parse.
var (
	ErrEmpty      = errors.New("hotkey: no keys")
	ErrUnknown    = errors.New("hotkey: unknown key")
	ErrTwoKeys    = errors.New("hotkey: more than one key")
	ErrNoModifier = errors.New("hotkey: a modifier-only shortcut needs a modifier")
	ErrFnSide     = errors.New("hotkey: fn has no sides")
)

// families in the order a chord is written: fn first, then macOS's order
// (⌃⌥⇧⌘).
var families = []string{proto.ModFn, proto.ModControl, proto.ModOption, proto.ModShift, proto.ModCommand}

var familyNames = map[string]string{
	"fn": proto.ModFn, "function": proto.ModFn, "globe": proto.ModFn,
	"control": proto.ModControl, "ctrl": proto.ModControl,
	"option": proto.ModOption, "opt": proto.ModOption, "alt": proto.ModOption,
	"shift":   proto.ModShift,
	"command": proto.ModCommand, "cmd": proto.ModCommand,
}

var spelled = map[string]string{
	proto.ModFn: "Fn", proto.ModControl: "Control", proto.ModOption: "Option", proto.ModShift: "Shift", proto.ModCommand: "Command",
}

// keyCodes are macOS virtual key codes (Carbon's kVK_*), by the
// grammar's name.
var keyCodes = func() map[string]int {
	m := map[string]int{
		"A": 0, "S": 1, "D": 2, "F": 3, "H": 4, "G": 5, "Z": 6, "X": 7, "C": 8, "V": 9, "B": 11, "Q": 12, "W": 13,
		"E": 14, "R": 15, "Y": 16, "T": 17, "1": 18, "2": 19, "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "9": 25,
		"7": 26, "-": 27, "8": 28, "0": 29, "]": 30, "O": 31, "U": 32, "[": 33, "I": 34, "P": 35, "Return": 36,
		"L": 37, "J": 38, "'": 39, "K": 40, ";": 41, "\\": 42, ",": 43, "/": 44, "N": 45, "M": 46, ".": 47,
		"Tab": 48, "Space": 49, "`": 50, "Delete": 51, "Escape": 53,
		"F17": 64, "F18": 79, "F19": 80, "F20": 90, "F5": 96, "F6": 97, "F7": 98, "F3": 99, "F8": 100, "F9": 101,
		"F11": 103, "F13": 105, "F16": 106, "F14": 107, "F10": 109, "F12": 111, "F15": 113, "Home": 115,
		"PageUp": 116, "ForwardDelete": 117, "F4": 118, "End": 119, "F2": 120, "PageDown": 121, "F1": 122,
		"Left": 123, "Right": 124, "Down": 125, "Up": 126,
	}
	return m
}()

var keyAliases = map[string]string{
	"space": "Space", "return": "Return", "enter": "Return", "tab": "Tab", "escape": "Escape", "esc": "Escape",
	"delete": "Delete", "backspace": "Delete", "forwarddelete": "ForwardDelete", "del": "ForwardDelete",
	"home": "Home", "end": "End", "pageup": "PageUp", "pagedown": "PageDown",
	"left": "Left", "right": "Right", "up": "Up", "down": "Down",
	"minus": "-", "equal": "=", "comma": ",", "period": ".", "slash": "/", "backslash": "\\",
	"semicolon": ";", "quote": "'", "backquote": "`", "grave": "`", "bracketleft": "[", "bracketright": "]",
}

// canonicalKey is the grammar's name of a key part, or "".
func canonicalKey(p string) string {
	if k, ok := keyAliases[strings.ToLower(p)]; ok {
		return k
	}
	up := strings.ToUpper(p)
	if _, ok := keyCodes[up]; ok {
		return up
	}
	if _, ok := keyCodes[p]; ok {
		return p
	}
	return ""
}

// mouseButton reads a mouse button part ("mouse4"): its name in the
// grammar and its number in macOS's events.
func mouseButton(p string) (name string, code int, ok bool) {
	digits, found := strings.CutPrefix(strings.ToLower(p), "mouse")
	n, err := strconv.Atoi(digits)
	if !found || err != nil || strconv.Itoa(n) != digits || n < 3 || n > 32 {
		return "", 0, false
	}
	return "Mouse" + digits, n - 1, true
}

// modifierPart reads a modifier part: its family and side.
func modifierPart(p string) (family, side string, ok bool) {
	l := strings.ToLower(strings.ReplaceAll(p, " ", ""))
	side = proto.SideAny
	switch {
	case strings.HasPrefix(l, "left") && len(l) > 4:
		side, l = proto.SideLeft, l[4:]
	case strings.HasPrefix(l, "right") && len(l) > 5:
		side, l = proto.SideRight, l[5:]
	}
	family, ok = familyNames[l]
	return family, side, ok
}

// Parse reads keys (see the package comment).
func Parse(keys string) (Chord, error) {
	keys = strings.TrimSpace(keys)
	if keys == "" {
		return Chord{}, ErrEmpty
	}
	parts := strings.Split(keys, "+")
	if strings.HasSuffix(keys, "++") { // "Control+Option++" is unlikely, but "+" is not a key here
		return Chord{}, fmt.Errorf("%w: +", ErrUnknown)
	}
	c := Chord{Mods: map[string]string{}}
	for _, raw := range parts {
		p := strings.TrimSpace(raw)
		if p == "" {
			return Chord{}, fmt.Errorf("%w in %q", ErrUnknown, keys)
		}
		if fam, side, ok := modifierPart(p); ok {
			if fam == proto.ModFn && side != proto.SideAny {
				return Chord{}, ErrFnSide
			}
			c.Mods[fam] = side
			continue
		}
		k := canonicalKey(p)
		code, ok := keyCodes[k]
		if !ok {
			k, code, ok = mouseButton(p)
		}
		if !ok {
			return Chord{}, fmt.Errorf("%w: %q", ErrUnknown, p)
		}
		if c.Key != "" {
			return Chord{}, ErrTwoKeys
		}
		c.Key, c.Code = k, code
	}
	if c.Key == "" && len(c.Mods) == 0 {
		return Chord{}, ErrNoModifier
	}
	return c, nil
}

// ModifierOnly reports whether the chord has no key (fn, right ⌘…).
func (c Chord) ModifierOnly() bool { return c.Key == "" }

// Mouse reports whether the chord's key is a mouse button.
func (c Chord) Mouse() bool { return strings.HasPrefix(c.Key, "Mouse") }

// String is the chord in the grammar's canonical spelling: fn first,
// then ⌃⌥⇧⌘, then the key ("Fn+Shift", "Control+Command+V").
func (c Chord) String() string {
	var parts []string
	for _, f := range families {
		side, ok := c.Mods[f]
		if !ok {
			continue
		}
		name := spelled[f]
		switch side {
		case proto.SideLeft:
			name = "Left" + name
		case proto.SideRight:
			name = "Right" + name
		}
		parts = append(parts, name)
	}
	if c.Key != "" {
		parts = append(parts, c.Key)
	}
	return strings.Join(parts, "+")
}

// Equal reports whether two chords are the same keys.
func (c Chord) Equal(o Chord) bool {
	if c.Key != o.Key || len(c.Mods) != len(o.Mods) {
		return false
	}
	for f, s := range c.Mods {
		if o.Mods[f] != s {
			return false
		}
	}
	return true
}

// Overlaps reports whether one press could match both chords: the same
// key and families, with sides that agree (any matches left and right).
func (c Chord) Overlaps(o Chord) bool {
	if c.Key != o.Key || len(c.Mods) != len(o.Mods) {
		return false
	}
	for f, s := range c.Mods {
		t, ok := o.Mods[f]
		if !ok {
			return false
		}
		if s != t && s != proto.SideAny && t != proto.SideAny {
			return false
		}
	}
	return true
}

// Accelerator is the chord as mygo.GlobalShortcut (Carbon) takes it, the
// fallback without Accessibility: only a key with ⌃, ⌥, ⇧ or ⌘, without
// fn and without sides (and not a mouse button).
func (c Chord) Accelerator() (string, bool) {
	if c.Key == "" || c.Mouse() || len(c.Mods) == 0 {
		return "", false
	}
	var parts []string
	for _, f := range families {
		side, ok := c.Mods[f]
		if !ok {
			continue
		}
		if f == proto.ModFn || side != proto.SideAny {
			return "", false
		}
		parts = append(parts, spelled[f])
	}
	key := c.Key
	switch key {
	case "ForwardDelete":
		key = "Delete"
	case "Delete":
		key = "Backspace"
	case "Return":
		key = "Enter"
	}
	return strings.Join(append(parts, key), "+"), true
}

// Behavior is the helper's behaviour of a settings trigger.
func Behavior(trigger string) string {
	switch trigger {
	case settings.TriggerDouble:
		return proto.BehaviorDoubleTap
	case settings.TriggerLong:
		return proto.BehaviorLongPress
	}
	return proto.BehaviorTap
}

// Features, as binding ids name them.
const (
	Transcribe = "transcribe"
	Translate  = "translate"
	Rewrite    = "rewrite"
	// PasteLast is the binding id of Features.PasteLast.
	PasteLast = "paste-last"
	// CancelID is the binding id of Features.Cancel: the helper reports
	// it only while active (proto.HotkeyCancel).
	CancelID = proto.HotkeyCancel
	// FinishID is the fixed Return binding that finishes a Transcribe
	// recording. Build includes it only when the app asks for it.
	FinishID = "finish"
	// Note is the binding id of Features.Note: it starts a Transcribe
	// session whose text becomes a note.
	Note = "note"
	// Task is Features.Task's: its text waits on the Tasks page.
	Task = "task"
	// SGLive is Features.SGLive.Shortcut's: it opens SGLive's bar, then turns
	// its microphone on and off. Its binding id is SGLiveOpen's.
	SGLive = "sglive"
	// SGLiveStop is Features.SGLive.StopShortcut's: it stops what SGLive does. Build
	// includes it only when the app asks for it, and not for Esc, which the
	// gateway sees itself.
	SGLiveStop = "sglive-stop"
	// SGLiveHold is the same for modifiers alone that are held: a tap ends with
	// their release, and a long one is none.
	SGLiveHold = SGLiveStop + "/hold"
	// Meeting is Features.Meeting's binding id (dev builds).
	Meeting = "meeting"
	// Session1 … Session3 are the binding ids of Features.Sessions: a
	// tap switches to session 1, 2 or 3 of the list, when it exists
	// (#4005).
	Session1 = "session-1"
	Session2 = "session-2"
	Session3 = "session-3"
	// SessionNext is the binding id of Features.Sessions' last entry: a
	// tap switches to the session after the current one, around.
	SessionNext = "session-next"
)

// Sessions lists the session bindings' ids as Features.Sessions holds
// their shortcuts: the slots in slot order, then SessionNext.
var Sessions = []string{Session1, Session2, Session3, SessionNext}

// SessionSlot is the index of a session binding id in Sessions (the slot
// it switches to, 0-based; SessionNext comes after the slots), false for
// any other id.
func SessionSlot(feature string) (int, bool) {
	i := slices.Index(Sessions, feature)
	return i, i >= 0
}

// Features lists the three features in the settings' order.
var Features = []string{Transcribe, Translate, Rewrite}

// ID is a feature binding's id: "transcribe/0".
func ID(feature string, i int) string { return feature + "/" + strconv.Itoa(i) }

// SGLiveOpen is the binding id of keys that open SGLive, and stops says that they
// also stop it. An event of an older configuration still tells both, and a change of
// either is another configuration.
func SGLiveOpen(keys string, stops bool) string {
	if stops {
		return SGLive + "/stop/" + keys
	}
	return SGLive + "/" + keys
}

// ParseSGLiveOpen splits an id of SGLiveOpen.
func ParseSGLiveOpen(id string) (keys string, stops, ok bool) {
	keys, ok = strings.CutPrefix(id, SGLive+"/")
	keys, stops = strings.CutPrefix(keys, "stop/")
	return keys, stops, ok
}

// ParseID splits a binding id: ("transcribe", 0, true); PasteLast, Note
// and the session slots are (id, 0, true); "cancel" and others are false.
func ParseID(id string) (feature string, index int, ok bool) {
	if id == PasteLast || id == Note || id == Task || id == Meeting {
		return id, 0, true
	}
	if _, ok := SessionSlot(id); ok {
		return id, 0, true
	}
	f, n, found := strings.Cut(id, "/")
	if !found {
		return "", 0, false
	}
	if f == Meeting {
		i, err := strconv.Atoi(n)
		if err != nil || i < 0 {
			return "", 0, false
		}
		return f, i, true
	}
	if !slices.Contains(Features, f) {
		return "", 0, false
	}
	i, err := strconv.Atoi(n)
	if err != nil || i < 0 {
		return "", 0, false
	}
	return f, i, true
}

// Carbon is a binding through mygo.GlobalShortcut.
type Carbon struct {
	ID          string
	Accelerator string
}

// Plan is what the shortcuts of the settings become.
type Plan struct {
	// Bindings go to the helper's event tap (hotkey.configure).
	Bindings []proto.HotkeyBinding
	// Cancel is the cancel shortcut (hotkey.configure's cancel): the
	// helper judges it only while active, so its keys are never taken
	// while nothing records. Nil when it is off or clashes with an
	// earlier binding.
	Cancel *proto.HotkeyBinding
	// Finish is the fixed Return binding that stops a Transcribe,
	// Translate or Rewrite recording (features.returnFinishes). Configure
	// includes it only while active.
	Finish *proto.HotkeyBinding
	// Carbon are the bindings that work without Accessibility, through
	// MyGo's Carbon shortcuts: keys with ⌃⌥⇧⌘ (no fn, no sides). They
	// fire on key down only, so a long press there acts as a tap.
	Carbon []Carbon
}

// Build turns the shortcuts of the features in enabled (and PasteLast,
// Note and the session slots) into bindings, in the settings' order
// (Transcribe, Translate, Rewrite, PasteLast, Note, Sessions), and
// Features.Cancel into the plan's cancel shortcut (a
// tap, judged only while active). Hotkeys that do not parse are left out
// (Check reports them), and so are Refused ones (a key alone) and, on
// Windows, its editing shortcuts (leftToSystem); so is a later duplicate
// of the same keys and behaviour.
func Build(f settings.Features, enabled []string) Plan {
	return buildOn(runtime.GOOS, f, enabled)
}

// buildOn is Build on goos.
func buildOn(goos string, f settings.Features, enabled []string) Plan {
	var p Plan
	type seen struct {
		c Chord
		b string
	}
	var taken []seen
	add := func(id string, h settings.Hotkey, behavior string) {
		c, err := Parse(h.Keys)
		if err != nil || Refused(c) || leftToSystem(goos, c) {
			return
		}
		for _, s := range taken {
			if s.c.Equal(c) && s.b == behavior {
				return
			}
		}
		taken = append(taken, seen{c, behavior})
		p.Bindings = append(p.Bindings, binding(id, c, behavior))
		if acc, ok := c.Accelerator(); ok {
			p.Carbon = append(p.Carbon, Carbon{ID: id, Accelerator: acc})
		}
	}
	// In the settings' order, as Check judges clashes: the first binding
	// of the same keys and behaviour wins.
	for _, feat := range Features {
		if !slices.Contains(enabled, feat) {
			continue
		}
		for i, h := range HotkeysOf(f, feat) {
			add(ID(feat, i), h, Behavior(h.Trigger))
		}
	}
	if f.PasteLast.Keys != "" {
		add(PasteLast, f.PasteLast, proto.BehaviorTap)
	}
	if f.Note.Keys != "" && !f.IsHidden(settings.HideNotes) {
		add(Note, f.Note, proto.BehaviorTap)
	}
	if f.TasksOn && f.Task.Keys != "" {
		add(Task, f.Task, Behavior(f.Task.Trigger))
	}
	for i, id := range Sessions {
		if f.SessionsOn && f.Sessions[i].Keys != "" {
			add(id, f.Sessions[i], proto.BehaviorTap)
		}
	}
	if slices.Contains(enabled, Meeting) {
		for i, h := range f.Meeting.Hotkeys {
			add(ID(Meeting, i), h, Behavior(h.Trigger))
		}
	}
	if c, err := Parse(f.SGLive.Shortcut.Keys); err == nil && f.SGLive.On { // last: every other feature keeps its keys
		add(SGLiveOpen(c.String(), SGLiveSharesKeys(f)), f.SGLive.Shortcut, proto.BehaviorTap)
	}
	if keys := SGLiveStopKeys(f); keys != settings.DefaultCancel && slices.Contains(enabled, SGLiveStop) {
		add(SGLiveStop, settings.Hotkey{Keys: keys}, proto.BehaviorTap) // left out if SGLive's own shortcut has these keys
		if c, err := Parse(keys); err == nil && c.ModifierOnly() {
			add(SGLiveHold, settings.Hotkey{Keys: keys}, proto.BehaviorLongPress)
		}
	}
	if slices.Contains(enabled, FinishID) {
		c, _ := Parse("Return")
		b := binding(FinishID, c, proto.BehaviorTap)
		p.Finish = &b
		taken = append(taken, seen{c, proto.BehaviorTap})
	}
	if f.Cancel.Keys != "" {
		if c, err := Parse(f.Cancel.Keys); err == nil {
			dup := false
			for _, s := range taken {
				if s.c.Equal(c) && s.b == proto.BehaviorTap {
					dup = true // an earlier binding wins, as Check reports
				}
			}
			if !dup {
				b := binding(CancelID, c, proto.BehaviorTap)
				p.Cancel = &b
			}
		}
	}
	return p
}

// binding is c as the helper's event tap takes it.
func binding(id string, c Chord, behavior string) proto.HotkeyBinding {
	b := proto.HotkeyBinding{ID: id, Modifiers: c.Mods, Behavior: behavior}
	code := c.Code
	switch {
	case c.Mouse():
		b.Button = &code
	case !c.ModifierOnly():
		b.Key = &code
	}
	return b
}

// UsesFn reports whether a binding of the plan holds fn (the helper then
// swallows fn's own events, so the 🌐 key's action does not run).
func (p Plan) UsesFn() bool {
	for _, b := range p.Bindings {
		if _, ok := b.Modifiers[proto.ModFn]; ok {
			return true
		}
	}
	return false
}

// Configure is the hotkey.configure of the plan; active while a session
// runs or the answer card shows (taps fire at once, the cancel shortcut
// is reported). Finish joins the ordinary bindings only while active,
// first so Return finishes the recording.
func (p Plan) Configure(active bool) proto.HotkeyConfigureParams {
	var bs []proto.HotkeyBinding
	if active && p.Finish != nil {
		bs = append(bs, *p.Finish)
	}
	bs = append(bs, p.Bindings...)
	if bs == nil {
		bs = []proto.HotkeyBinding{}
	}
	// The double-tap window is left to the helper: the system's double-click
	// interval (at most 800 ms, else 500).
	return proto.HotkeyConfigureParams{Bindings: bs, SwallowFn: p.UsesFn(), Active: active, Cancel: p.Cancel}
}

// ModeNext is the binding ID of the key that switches a recording to the
// next feature (Transcribe, Translate, Rewrite, around): Tab, bound only
// while a session that can switch records or recognises, so Tab reaches
// the app in front at any other time. Its id carries the session's
// generation, as the card's keys do.
const ModeNext = "mode.next"

// ModeBindings are the switching key as the helper's event tap takes it:
// bare Tab, swallowed while bound. A bare cancel key on Tab keeps it.
func ModeBindings(generation uint64, cancel *proto.HotkeyBinding) []proto.HotkeyBinding {
	b := binding(ModeNext, Chord{Key: "Tab", Code: keyCodes["Tab"], Mods: map[string]string{}}, proto.BehaviorTap)
	if cancel != nil && len(cancel.Modifiers) == 0 && cancel.Key != nil && *cancel.Key == *b.Key {
		return nil
	}
	b.ID = fmt.Sprintf("%s/%d", ModeNext, generation)
	return []proto.HotkeyBinding{b}
}

// ModeAction reads a generation-qualified switching binding id.
func ModeAction(id string) (generation uint64, ok bool) {
	rest, found := strings.CutPrefix(id, ModeNext+"/")
	if !found {
		return 0, false
	}
	generation, err := strconv.ParseUint(rest, 10, 64)
	if err != nil || generation == 0 {
		return 0, false
	}
	return generation, true
}

// NextFeature is the feature after current in the switching order
// (Transcribe, Translate, Rewrite, around), skipping the hidden ones;
// "" when no other is shown.
func NextFeature(current string, shown func(feature string) bool) string {
	at := slices.Index(Features, current)
	if at < 0 {
		return ""
	}
	for step := 1; step < len(Features); step++ {
		next := Features[(at+step)%len(Features)]
		if shown == nil || shown(next) {
			return next
		}
	}
	return ""
}

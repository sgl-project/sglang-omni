package hotkey

import (
	"runtime"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// Problem codes of Check.
const (
	// ProblemInvalid: the keys do not parse (Err says why).
	ProblemInvalid = "invalid"
	// ProblemDuplicate: the feature has these keys twice (whatever the
	// triggers).
	ProblemDuplicate = "duplicate"
	// ProblemConflict: another feature (or PasteLast) has the same keys
	// with the same trigger; the first one in the settings' order wins.
	ProblemConflict = "conflict"
	// ProblemSystem: the system (or most apps) use these keys (System
	// names them).
	ProblemSystem = "system"
	// ProblemBareKey: a key alone (Refused), which would be taken from
	// every app: never bound (Build).
	ProblemBareKey = "bareKey"
	// ProblemNoFn: the keys need fn, which Windows never reports (the
	// keyboard keeps it to itself), so they never fire there.
	ProblemNoFn = "noFn"
)

// Refused reports whether c may not be a shortcut (Cancel's aside, which
// is taken only while a session records): a key with no modifier, fn
// included. A modifier alone (Right ⌥, fn), an F-key or a mouse button is
// fine: it types nothing. 11-24: Delete pressed to clear the shortcut
// field saved a bare Delete, and each Delete then started a dictation in
// every app.
func Refused(c Chord) bool {
	return !c.ModifierOnly() && len(c.Mods) == 0 && !isFKey(c.Key) && !c.Mouse()
}

// Problem is something wrong with one binding: Feature's Index-th hotkey
// (PasteLast: index 0).
type Problem struct {
	Feature string
	Index   int
	Code    string
	// Other and OtherIndex are the binding it clashes with (duplicate,
	// conflict).
	Other      string
	OtherIndex int
	// System is the system shortcut it takes (SystemSpotlight…).
	System string
	// Alternatives are shortcuts not already assigned in Voxt.
	Alternatives []string
	Err          error
}

// RequiresChange distinguishes a conflict from advice about a usable shortcut.
func (p Problem) RequiresChange() bool {
	return p.System != SystemGlobe
}

// System shortcuts Check warns about. The names are macOS's; on Windows
// the same codes stand for its shortcuts of the same kind (Windows
// search, File Explorer, Task view…), and SystemWinKey for the Win key's
// other shortcuts.
const (
	SystemSpotlight    = "spotlight"
	SystemFinderSearch = "finderSearch"
	SystemInputSource  = "inputSource"
	SystemGlobe        = "globe" // The Mac's fn action is configurable, so only warn.
	SystemAppSwitcher  = "appSwitcher"
	SystemWindows      = "windowSwitcher"
	SystemEditing      = "editing" // ⌘C, ⌘V, ⌘X, ⌘Z, ⌘A, ⌘S, ⌘Q, ⌘W, ⌘H, ⌘M; Ctrl+C, Ctrl+V… and Alt+F4 on Windows
	SystemWinKey       = "winKey"  // Windows only: Win+D, Win+L, Win+V…
)

var macChords = func() map[string]string {
	m := map[string]string{
		"Command+Space":        SystemSpotlight,
		"Option+Command+Space": SystemFinderSearch,
		"Control+Space":        SystemInputSource,
		"Control+Option+Space": SystemInputSource,
		"Fn":                   SystemGlobe,
		"Fn+Space":             SystemInputSource,
		"Command+Tab":          SystemAppSwitcher,
		"Command+`":            SystemWindows,
	}
	for _, k := range []string{"C", "V", "X", "Z", "A", "S", "Q", "W", "H", "M"} {
		m["Command+"+k] = SystemEditing
	}
	return m
}()

// windowsChords are Windows's own shortcuts, in the grammar's names: on
// Windows Command is the Win key, Option is Alt and Control is Ctrl
// (helper-windows). A matched shortcut swallows its keys, so one of these
// would take copy, paste or a Win key shortcut from every app.
var windowsChords = func() map[string]string {
	m := map[string]string{}
	add := func(sys string, keys ...string) {
		for _, k := range keys {
			c, err := Parse(k)
			if err != nil {
				panic("hotkey: windowsChords: " + k + ": " + err.Error())
			}
			m[c.String()] = sys
		}
	}
	add(SystemSpotlight, "Command+S", "Command+Q")
	add(SystemFinderSearch, "Command+E")
	add(SystemInputSource, "Command+Space", "Shift+Command+Space", "Control+Space", "Shift+Control+Space")
	add(SystemAppSwitcher, "Option+Tab", "Shift+Option+Tab", "Control+Option+Tab", "Option+Escape")
	add(SystemWindows, "Command+Tab")
	add(SystemEditing, "Option+F4", "Control+F4")
	for _, k := range []string{"C", "V", "X", "Z", "Y", "A", "S", "W"} {
		add(SystemEditing, "Control+"+k)
	}
	add(SystemWinKey, "Command+.", "Command+;", "Shift+Command+S", "Control+Shift+Escape", "Command+Option+Space")
	for _, k := range []string{"A", "B", "C", "D", "G", "H", "I", "K", "L", "M", "N", "P", "R", "T", "U", "V", "W", "X", "Z"} {
		add(SystemWinKey, "Command+"+k)
	}
	return m
}()

// SystemShortcut names the system shortcut c takes on this computer, ""
// for none.
func SystemShortcut(c Chord) string {
	return systemShortcutOn(runtime.GOOS, c)
}

// systemShortcutOn is SystemShortcut on goos's table.
func systemShortcutOn(goos string, c Chord) string {
	// Sides do not matter to the system's shortcuts.
	plain := Chord{Mods: map[string]string{}, Key: c.Key}
	for f := range c.Mods {
		plain.Mods[f] = proto.SideAny
	}
	if goos == "windows" {
		return windowsChords[plain.String()]
	}
	return macChords[plain.String()]
}

// leftToSystem reports whether Voxt leaves c to the system and binds it
// to nothing (Build): on Windows a matched shortcut swallows its keys, so
// an editing shortcut, such as Ctrl+C saved before Settings refused it,
// would take copy or paste from every app. macOS keeps such a shortcut and
// warns.
func leftToSystem(goos string, c Chord) bool {
	return goos == "windows" && systemShortcutOn(goos, c) == SystemEditing
}

// NeedsTap reports whether a hotkey works only through the helper's
// event tap, that is with Accessibility: fn, a modifier-only chord, a
// sided modifier, a double tap or a long press. Without it VoxtNew falls
// back to Carbon shortcuts, which know none of these.
func NeedsTap(h settings.Hotkey) bool {
	c, err := Parse(h.Keys)
	if err != nil {
		return false
	}
	if _, ok := c.Accelerator(); !ok {
		return true
	}
	return h.Trigger == settings.TriggerDouble || h.Trigger == settings.TriggerLong
}

// globeWarning avoids suggesting a shortcut another Voxt binding already uses.
func globeWarning(f settings.Features, feature string, index int) Problem {
	p := Problem{Feature: feature, Index: index, Code: ProblemSystem, System: SystemGlobe}
	for _, keys := range []string{settings.DefaultTranscribe, "Control+Option+K"} {
		if chord, err := Parse(keys); err == nil && TakenBy(f, feature, index, chord) == "" {
			p.Alternatives = append(p.Alternatives, keys)
		}
	}
	return p
}

// Check lists the problems of the shortcuts in f, in the settings' order
// (Transcribe, Translate, Rewrite, PasteLast, Note, Task, Meeting, Sessions, Cancel, SGLive, its stop).
// A clash is reported on the later binding.
func Check(f settings.Features) []Problem {
	return checkOn(runtime.GOOS, f)
}

// checkOn is Check with goos's system shortcuts.
func checkOn(goos string, f settings.Features) []Problem {
	type entry struct {
		feature string
		index   int
		chord   Chord
		trigger string
	}
	var out []Problem
	var seen []entry
	all := append(append([]string{}, Features...), PasteLast, Note, Task, Meeting)
	all = append(append(all, Sessions...), CancelID, SGLive, SGLiveStop)
	for _, feat := range all {
		for i, h := range HotkeysOf(f, feat) {
			c, err := Parse(h.Keys)
			if err != nil {
				out = append(out, Problem{Feature: feat, Index: i, Code: ProblemInvalid, Err: err})
				continue
			}
			trigger := h.Trigger
			_, isSession := SessionSlot(feat)
			if trigger == "" || feat == PasteLast || feat == Note || feat == SGLive || feat == SGLiveStop || feat == CancelID || isSession {
				trigger = settings.TriggerTap
			}
			clash := false
			for _, s := range seen {
				if !s.chord.Overlaps(c) || mayShare(s.feature, feat, s.chord, c) {
					continue
				}
				switch {
				case s.feature == feat:
					out = append(out, Problem{Feature: feat, Index: i, Code: ProblemDuplicate, Other: s.feature, OtherIndex: s.index})
					clash = true
				case s.trigger == trigger:
					out = append(out, Problem{Feature: feat, Index: i, Code: ProblemConflict, Other: s.feature, OtherIndex: s.index})
					clash = true
				}
				if clash {
					break
				}
			}
			if !clash {
				_, fn := c.Mods[proto.ModFn]
				sys := systemShortcutOn(goos, c)
				switch {
				case fn && goos == "windows":
					out = append(out, Problem{Feature: feat, Index: i, Code: ProblemNoFn})
				case sys == SystemGlobe:
					// The fn preset already warns in its picker.
					if feat != Transcribe || settings.PresetOf(f) != settings.PresetFn {
						out = append(out, globeWarning(f, feat, i))
					}
				case sys != "":
					out = append(out, Problem{Feature: feat, Index: i, Code: ProblemSystem, System: sys})
				case Refused(c) && feat != CancelID:
					// Cancel may be a bare key: it is only taken while a
					// session records or the answer card shows.
					out = append(out, Problem{Feature: feat, Index: i, Code: ProblemBareKey})
				}
			}
			seen = append(seen, entry{feat, i, c, trigger})
		}
	}
	return out
}

// ProblemsOf are the problems of one feature's bindings, by index.
func ProblemsOf(ps []Problem, feature string) map[int][]Problem {
	out := map[int][]Problem{}
	for _, p := range ps {
		if p.Feature == feature {
			out[p.Index] = append(out[p.Index], p)
		}
	}
	return out
}

// isFKey reports whether a key is F1–F20.
func isFKey(k string) bool {
	if len(k) < 2 || k[0] != 'F' || strings.Trim(k[1:], "0123456789") != "" {
		return false // ForwardDelete starts with F too
	}
	_, ok := keyCodes[k]
	return ok
}

package main

import (
	"errors"
	"strconv"
	"strings"
	"time"

	"github.com/hehehai/actnowkit/shortcuts"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/macx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

const (
	keysTimeout   = 15 * time.Second
	refusalShows  = 1800 * time.Millisecond
	deleteKeys    = "Delete"
	escapeKeys    = settings.DefaultCancel
	helperKeyWait = keysTimeout + 5*time.Second
)

// keyRecorderState is the shortcut being recorded. Voxt's own shortcuts are
// paused as long as it is, by the helper and here (hotkeyFired), so that no
// key pressed starts anything: every way out goes through stopKeys.
type keyRecorderState struct {
	keyRecording
	turn     int  // counts the recordings: an answer to an earlier one is late
	shown    bool // this frame has the button
	sequence int  // of hotkey.pause
}

// recordKeys starts recording the shortcut of the key button id.
func (a *app) recordKeys(id string) {
	a.keyRec.turn++
	a.keyRec.keyRecording = keyRecording{ID: id, Still: a.prefs.Appearance.ReduceMotion,
		Window: !a.hstatus.Has(proto.MethodHotkeyRecord) || !a.hotkeys.Accessibility}
	a.keyRec.shown = true
	a.pauseHotkeys(true)
	a.listenForKeys()
}

// listenForKeys waits for the next keys, at most keysTimeout.
func (a *app) listenForKeys() {
	turn, press := a.keyRec.turn, a.keyRec.Press
	a.later(keysTimeout, func() {
		if turn == a.keyRec.turn && press == a.keyRec.Press {
			a.keysTimedOut()
		}
	})
	if a.keyRec.Window {
		return
	}
	helperCall(a, proto.MethodHotkeyRecord, proto.HotkeyRecordParams{TimeoutSeconds: keysTimeout.Seconds()}, helperKeyWait, func(res proto.HotkeyRecordResult, err error) {
		if turn != a.keyRec.turn {
			return
		}
		var problem *proto.Error
		switch {
		case err == nil:
			chord, err := hotkey.Parse(res.Keys)
			a.pressKeys(chord.String(), err == nil)
		case errors.As(err, &problem) && problem.Code == proto.CodePermissionDenied:
			a.keyRec.Window = true
		case errors.As(err, &problem) && problem.Code == proto.CodeTimeout:
			a.keysTimedOut()
		case errors.As(err, &problem) && problem.Code == proto.CodeCancelled:
			a.listenForKeys() // the cancel of an earlier recording came after this one began
		default:
			a.stopKeys()
		}
	})
}

var shortcutFilters = macx.ShortcutFilters

// Both the app and the helper have a deadline. Stop first so the other
// callback is stale and the old binding works while we look up candidates.
func (a *app) keysTimedOut() {
	heard, window := a.keyRec.Press != 0, a.keyRec.Window
	a.stopKeys()
	if heard {
		return // a rejected key already got its own explanation
	}
	turn := a.keyRec.turn
	a.async(func() {
		var names []string
		if !window {
			names = shortcutFilters()
		}
		a.post(func() {
			if a.keyRec.turn != turn {
				return
			}
			if len(names) > 0 {
				apps := strings.Join(names[:min(2, len(names))], ", ")
				a.toast(i18n.T("No shortcut received. Check for conflicts with %s.", apps))
			} else {
				a.toast(i18n.T("No shortcut received. Click the shortcut to try again."))
			}
		})
	})
}

// stopKeys ends the recording, if one runs, and lets the shortcuts work
// again (the helper waits until every key is up).
func (a *app) stopKeys() {
	if a.keyRec.ID == "" {
		return
	}
	helper := !a.keyRec.Window
	a.keyRec.turn++
	a.keyRec.keyRecording = keyRecording{}
	if helper {
		helperCall(a, proto.MethodHotkeyCancelRecord, proto.Empty{}, 5*time.Second, func(proto.Empty, error) {})
	}
	a.pauseHotkeys(false)
}

func (a *app) pauseHotkeys(on bool) {
	a.keyRec.sequence++
	if a.hstatus.Has(proto.MethodHotkeyPause) {
		helperCall(a, proto.MethodHotkeyPause, proto.HotkeyPauseParams{Paused: on, Sequence: a.keyRec.sequence}, 5*time.Second, func(proto.Empty, error) {})
	}
	a.syncHotkeys() // the Carbon ones
}

func (a *app) keysShown() { a.keyRec.shown = true }

// keysFrame ends a frame: a recording whose button is gone is over.
func (a *app) keysFrame() {
	if !a.keyRec.shown {
		a.stopKeys()
	}
	a.keyRec.shown = false
}

// pressKeys takes the keys pressed; known: the grammar has a name for them.
func (a *app) pressKeys(keys string, known bool) {
	if a.keyRec.ID == "" {
		return
	}
	a.keyRec.Press++
	feature, index := keysOf(a.keyRec.ID)
	cancel := feature == hotkey.CancelID // taken only while a session records: a key alone, Escape itself
	chord, err := hotkey.Parse(keys)
	refusal := ""
	switch {
	case !known || err != nil:
		refusal = i18n.T("Can’t use that key")
	case keys == escapeKeys && feature == hotkey.SGLiveStop:
		a.saveKeys(feature, index, "") // Esc is what it is without another one
		return
	case keys == escapeKeys && !cancel:
		a.stopKeys()
		return
	case keys == deleteKeys:
		a.saveKeys(feature, index, "")
		return
	case hotkey.Refused(chord) && !cancel:
		refusal = i18n.Platform("Add ⌃, ⌥, ⇧ or ⌘", "Add Ctrl, Alt, Shift or Win")
	case hotkey.SystemShortcut(chord) != "":
		refusal = i18n.X("shortcut", "Used by %s", uitext.SystemName())
	default:
		if other := hotkey.TakenBy(a.prefs.Features, feature, index, chord); other != "" {
			refusal = i18n.X("shortcut", "Used by %s", uitext.FeatureTitleFor(i18n.CurrentTranslator(), other))
		} else if app := a.keysOfApp(keys); app != "" {
			refusal = i18n.X("shortcut", "Used by %s", app)
		}
	}
	if refusal == "" {
		a.saveKeys(feature, index, keys)
		return
	}
	a.keyRec.Refused = refusal
	turn, press := a.keyRec.turn, a.keyRec.Press
	a.later(refusalShows, func() {
		if turn == a.keyRec.turn && press == a.keyRec.Press {
			a.keyRec.Refused = ""
		}
	})
	a.listenForKeys()
}

// keysOfApp names the app of the ActNow family that has keys, "" for none.
// macOS does not say which keys other apps took.
func (a *app) keysOfApp(keys string) string {
	normalized, err := shortcuts.Normalize(keys)
	if err != nil || a.fam == nil {
		return ""
	}
	for _, hit := range a.fam.UsedBy(normalized) {
		return familyAppName(hit.App)
	}
	return ""
}

func (a *app) saveKeys(feature string, index int, keys string) {
	a.stopKeys()
	if feature == hotkey.SGLive || feature == hotkey.SGLiveStop {
		a.updateSGLive(func(s *settings.SGLive) {
			f := settings.Features{SGLive: *s}
			hotkey.SetKeys(&f, feature, index, keys)
			*s = f.SGLive
		})
		a.syncHotkeys() // before the save, which can be slow or fail: the keys in view must stop SGLive
		return
	}
	a.updateSettings(func(s *settings.Settings) { hotkey.SetKeys(&s.Features, feature, index, keys) })
}

// keysOf is the shortcut a key button's id is about.
func keysOf(id string) (feature string, index int) {
	parts := strings.Split(id, "/")
	if len(parts) > 1 {
		index, _ = strconv.Atoi(parts[1])
	}
	return parts[0], index
}

// keyNotice is what feature's page says while no key starts it, nil with one.
func (a *app) keyNotice(feature string) *keyNoticeViewState {
	return buildKeyNoticeViewState(i18n.CurrentTranslator(), a.keyRec.keyRecording, a.prefs.Features, feature)
}

var triggers = []string{settings.TriggerTap, settings.TriggerDouble, settings.TriggerLong}

func triggerIndex(trigger string) int {
	for index, known := range triggers {
		if known == trigger {
			return index
		}
	}
	return 0
}

func (a *app) setShortcutTrigger(id string, trigger int) {
	feature, index := keysOf(id)
	a.updateSettings(func(s *settings.Settings) { hotkey.SetTrigger(&s.Features, feature, index, triggers[trigger]) })
}

func (a *app) removeShortcut(id string) {
	feature, index := keysOf(id)
	a.saveKeys(feature, index, "")
}

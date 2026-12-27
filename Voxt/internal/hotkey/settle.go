package hotkey

import (
	"slices"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// bound are the ids with keys, the ones that keep them first: two of them
// never have the same (Settle, TakenBy), but for SGLive's two. SGLive is last: turning it on
// takes no other feature's keys.
var bound = slices.Concat([]string{Transcribe, Translate, Rewrite, Note, Meeting, Task, PasteLast, CancelID}, Sessions, []string{SGLive, SGLiveStop})

// SetKeys gives feature's index-th shortcut keys, "" for none; a new one is
// tapped. It replaces the slice it changes, so that a copy of f keeps the
// old one.
func SetKeys(f *settings.Features, feature string, index int, keys string) {
	one := func(h *settings.Hotkey) {
		h.Keys = keys
		if h.Trigger == "" {
			h.Trigger = settings.TriggerTap
		}
	}
	var list *[]settings.Hotkey
	switch feature {
	case Transcribe:
		list = &f.Transcribe.Hotkeys
	case Translate:
		list = &f.Translate.Hotkeys
	case Rewrite:
		list = &f.Rewrite.Hotkeys
	case Meeting:
		list = &f.Meeting.Hotkeys
	case Note:
		one(&f.Note)
		return
	case Task:
		one(&f.Task)
		return
	case SGLive:
		one(&f.SGLive.Shortcut)
		return
	case SGLiveStop:
		one(&f.SGLive.StopShortcut)
		return
	case PasteLast:
		one(&f.PasteLast)
		return
	case CancelID:
		one(&f.Cancel)
		return
	default:
		if slot, ok := SessionSlot(feature); ok {
			one(&f.Sessions[slot])
		}
		return
	}
	hs := slices.Clone(*list)
	switch {
	case index < len(hs) && keys == "":
		hs = slices.Delete(hs, index, index+1)
	case index < len(hs):
		hs[index].Keys = keys
	case keys != "":
		hs = append(hs, settings.Hotkey{Keys: keys, Trigger: settings.TriggerTap})
	}
	*list = hs
}

// SetTrigger changes how feature's index-th shortcut is pressed.
func SetTrigger(f *settings.Features, feature string, index int, trigger string) {
	if feature == Task {
		f.Task.Trigger = trigger
		return
	}
	for _, list := range []struct {
		feature string
		keys    *[]settings.Hotkey
	}{{Transcribe, &f.Transcribe.Hotkeys}, {Translate, &f.Translate.Hotkeys}, {Rewrite, &f.Rewrite.Hotkeys}} {
		if list.feature == feature && index < len(*list.keys) {
			*list.keys = slices.Clone(*list.keys)
			(*list.keys)[index].Trigger = trigger
		}
	}
}

// TakenBy is the feature that has c as another shortcut than feature's
// index-th, "" for none. A key is one feature's, however it is pressed.
func TakenBy(f settings.Features, feature string, index int, c Chord) string {
	for _, other := range bound {
		for i, h := range HotkeysOf(f, other) {
			if other == feature && i == index {
				continue
			}
			if theirs, err := Parse(h.Keys); err == nil && theirs.Overlaps(c) && !mayShare(feature, other, c, theirs) {
				return other
			}
		}
	}
	return ""
}

// Settle takes keys two shortcuts have (settings from before they were
// refused, or written by hand) from the later one, which is then not set:
// its page asks for a key.
func Settle(f *settings.Features) {
	type keys struct {
		feature string
		chord   Chord
	}
	var seen []keys
	for _, feature := range bound {
		for i := 0; i < len(HotkeysOf(*f, feature)); {
			c, err := Parse(HotkeysOf(*f, feature)[i].Keys)
			if err == nil && slices.ContainsFunc(seen, func(k keys) bool { return k.chord.Overlaps(c) && !mayShare(k.feature, feature, k.chord, c) }) {
				SetKeys(f, feature, i, "")
				continue
			}
			if err == nil {
				seen = append(seen, keys{feature, c})
			}
			i++
		}
	}
}

package main

import (
	"slices"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

func (b *barApp) stopWith(keys string) {
	b.updateSettings(func(s *settings.Settings) { s.Features.SGLive.StopShortcut.Keys = keys })
	b.syncHotkeys()
}

func (b *barApp) fire(binding, phase string) {
	b.hotkeyFired(proto.HotkeyEventParams{Binding: binding, Phase: phase})
}

func (b *barApp) binds(id string) bool {
	return slices.ContainsFunc(b.hotkeyPlan().Bindings, func(h proto.HotkeyBinding) bool { return h.ID == id })
}

// openID is the binding of the shortcut that opens SGLive, as the helper gets it.
func (b *barApp) openID() string {
	for _, h := range b.hotkeyPlan().Bindings {
		if _, _, ok := hotkey.ParseSGLiveOpen(h.ID); ok {
			return h.ID
		}
	}
	return ""
}

func stopLine(keys string) string { return `{"stop_keys":"` + uitext.HotkeyText(keys) + `"}` }

// TestSGLiveStopShortcut: another shortcut stops instead of Esc, and Voxt has it
// only while the bar is open.
func TestSGLiveStopShortcut(t *testing.T) {
	b := newBarApp(t, "", func(s *settings.Settings) { s.Features.SGLive.StopShortcut.Keys = "Option+Escape" })
	b.fire(hotkey.SGLiveStop, proto.PhaseTrigger) // without a bar
	if b.binds(hotkey.SGLiveStop) {
		t.Error("it takes the keys of other apps while the bar is closed")
	}
	b.openSGLive(false)
	b.phase(sgliveOpen)
	b.said(stopLine("Option+Escape"), 1)
	if !b.binds(hotkey.SGLiveStop) || b.binds(hotkey.SGLiveHold) {
		t.Errorf("bindings %+v", b.hotkeyPlan().Bindings)
	}
	b.hotkeyFired(escapeKey)
	b.fire(hotkey.SGLiveStop, proto.PhaseTrigger)
	b.said(`{"stop":true}`, 1)
	late := proto.HotkeyEventParams{Binding: hotkey.SGLiveStop, Phase: proto.PhaseTrigger, Generation: 1}
	b.hotkeyGen = 5
	b.hotkeyFired(late)
	b.said(`{"stop":true}`, 2)
	b.keyRec.ID = "note/0"
	b.fire(hotkey.SGLiveStop, proto.PhaseTrigger)
	b.said(`{"stop":true}`, 3)
	b.keyRec.ID = ""

	b.stopWith("RightControl")
	b.said(stopLine("RightControl"), 1)
	if !b.binds(hotkey.SGLiveStop) || !b.binds(hotkey.SGLiveHold) {
		t.Errorf("bindings %+v", b.hotkeyPlan().Bindings)
	}
	b.fire(hotkey.SGLiveHold, proto.PhaseDown)
	b.fire(hotkey.SGLiveHold, proto.PhaseUp)
	b.said(`{"stop":true}`, 4)

	b.stopWith("not a key")
	b.said(`{"stop_keys":""}`, 1)
	b.hotkeyFired(escapeKey)
	b.said(`{"stop":true}`, 5)
}

// TestSGLiveOneShortcut: the gateway decides whether a press stops a task or is for
// the microphone, and a late press only stops.
func TestSGLiveOneShortcut(t *testing.T) {
	b := newBarApp(t, "", func(s *settings.Settings) { s.Features.SGLive.StopShortcut = s.Features.SGLive.Shortcut })
	b.press()
	b.pump("the microphone", func() bool { return b.sgliveNow().Mic })
	if b.binds(hotkey.SGLiveStop) || !b.binds(hotkey.SGLiveOpen("Control+Option+S", true)) {
		t.Errorf("bindings %+v", b.hotkeyPlan().Bindings)
	}
	b.press()
	b.said(`{"stop_or_mic":false}`, 1)
	b.pump("the microphone as it is", func() bool { return b.bar.wantMic }) // the fake gateway stopped a task
	b.press()
	b.said(`{"stop_or_mic":false}`, 2)
	b.hotkeyGen = 5
	b.hotkeyFired(proto.HotkeyEventParams{Binding: hotkey.SGLiveOpen("Control+Option+S", true), Phase: proto.PhaseTrigger, Generation: 1})
	b.said(`{"stop":true}`, 1)
	b.keyRec.ID = "note/0"
	b.press()
	b.said(`{"stop":true}`, 2)
	b.keyRec.ID = ""

	b.bar.wantMic = false
	b.sgliveHolds.count(1)
	b.press()
	b.said(`{"stop":true}`, 3)
	b.sgliveHolds.count(-1)
}

// TestSGLiveStopWithoutTheHelper: nobody would hear the shortcut then.
func TestSGLiveStopWithoutTheHelper(t *testing.T) {
	b := newBarApp(t, "", func(s *settings.Settings) { s.Features.SGLive.StopShortcut.Keys = "Option+Escape" })
	b.openSGLive(false)
	b.phase(sgliveOpen)
	b.said(stopLine("Option+Escape"), 1)
	lost, err := proto.NewNotification(proto.MethodHotkeyState, proto.HotkeyStatus{})
	if err != nil {
		t.Fatal(err)
	}
	b.helperNotified(lost)
	b.said(`{"stop_keys":""}`, 1)
}

func TestSGLiveStopSetting(t *testing.T) {
	a, tt, _, _ := newSGLiveApp(t)
	press := func(from string, mods ui.Modifiers, key ui.Key) {
		t.Helper()
		if err := tt.ClickControl("Stop SGLive " + from); err != nil {
			t.Fatal(err)
		}
		frames(tt)
		tt.Key(mods, key)
		frames(tt)
	}
	press("Esc", ui.Ctrl|ui.Alt, ui.KeyV)
	if s := sgliveSaved(a).StopShortcut; s.Keys != "" || !has(tt, "Used by Paste the last result") {
		t.Fatalf("took the keys of another feature: %+v", s)
	}
	tt.Key(ui.Shift, ui.KeyEscape)
	frames(tt)
	if s := sgliveSaved(a).StopShortcut; s != (settings.Hotkey{Keys: "Shift+Escape", Trigger: settings.TriggerTap}) {
		t.Fatalf("saved %+v", s)
	}
	name := uitext.HotkeyText("Shift+Escape") // free on macOS and Windows (Alt+Esc switches windows there)
	if state := a.sglivePageModel(); state.StopKeys != name || state.StopKey.Text != name {
		t.Errorf("the page shows %+v", state)
	}
	row := func() string {
		rows := a.shortcutsSettingsModel().Rows
		i := slices.IndexFunc(rows, func(row settingsShortcutRowViewState) bool { return row.Feature == hotkey.SGLiveStop })
		return rows[i].KeyText
	}
	if row() != name {
		t.Errorf("Settings → Shortcuts shows %q", row())
	}
	press(name, 0, ui.KeyEscape)
	if s := sgliveSaved(a).StopShortcut; s.Keys != "" || a.sgliveSettingsModel().StopKeys != "Esc" || row() != "Esc" {
		t.Fatalf("Esc again: %+v, %q", s, row())
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.SGLive.Shortcut.Keys = "Control+Option+J" })
	frames(tt)
	press("Esc", ui.Ctrl|ui.Alt, ui.KeyJ)
	s := sgliveSaved(a)
	if s.StopShortcut.Keys != "Control+Option+J" || s.Shortcut.Keys != "Control+Option+J" || !strings.Contains(a.sgliveSettingsModel().KeysDo, "stops a running task") {
		t.Fatalf("one shortcut for both: %+v", s)
	}
}

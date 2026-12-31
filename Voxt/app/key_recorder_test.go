package main

import (
	"encoding/json"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// shortcutsTester is Settings → Shortcuts; later holds what is due later.
func shortcutsTester(t *testing.T) (a *app, tt *ui.Tester, later func(time.Duration)) {
	t.Helper()
	a, _, tt = newTestApp(t)
	due := map[time.Duration][]func(){}
	a.laterHook = func(d time.Duration, fn func()) { due[d] = append(due[d], fn) }
	tt.SetSize(windowWidth, 2800)
	a.navigate("/settings/shortcuts")
	frames(tt)
	return a, tt, func(d time.Duration) {
		fns := due[d]
		due[d] = nil
		for _, fn := range fns {
			fn()
		}
		frames(tt)
	}
}

func noteKeys(a *app) string { return a.lib.settings.Get().Features.Note.Keys }

// A click records in place; free keys are saved and leave the recorder.
func TestKeyRecorder(t *testing.T) {
	a, tt, _ := shortcutsTester(t)
	clickControl(t, tt, "Save a note Right ⌘")
	if a.keyRec.ID != "note/0" || !hasExact(tt, "Type shortcut…") || !tt.Focused("Save a note Type shortcut…") {
		t.Fatalf("not recording: %+v, %q", a.keyRec, tt.Texts())
	}
	tt.Key(ui.Ctrl|ui.Shift|ui.Super, ui.KeyK)
	frames(tt)
	if noteKeys(a) != "Control+Shift+Command+K" || a.keyRec.ID != "" || !hasExact(tt, "⌃⇧⌘K") {
		t.Fatalf("saved %q, %+v", noteKeys(a), a.keyRec)
	}
	clickControl(t, tt, "Save a note ⌃⇧⌘K")
	tt.Key(ui.Cmd, ui.KeyMinus)
	frames(tt)
	if !strings.HasSuffix(noteKeys(a), "+-") || a.prefs.Appearance.Scale != 1 {
		t.Fatalf("recording the size shortcut saved %q at scale %g", noteKeys(a), a.prefs.Appearance.Scale)
	}
}

func TestInterfaceSizeKeyRecorder(t *testing.T) {
	a, tt, _ := shortcutsTester(t)
	press := func(mods ui.Modifiers, key ui.Key) {
		tt.Key(mods, key)
		frames(tt)
	}
	clickControl(t, tt, "Increase interface size ⌘+")
	for _, k := range []ui.Key{ui.KeyK, ui.KeyMinus} {
		press(ui.Cmd, k)
		if a.keyRec.Refused == "" || a.prefs.Appearance.Scale != 1 {
			t.Fatalf("reserved or duplicate key %v: %+v", k, a.keyRec)
		}
	}
	press(0, ui.KeyU)
	if a.keyRec.Refused == "" {
		t.Fatal("a letter alone must remain available for typing")
	}
	press(ui.Cmd|ui.Alt, ui.KeyU)
	want, _ := pressedKeys(ui.InputEvent{Mods: ui.Cmd | ui.Alt, Key: ui.KeyU})
	if got := a.settings.Get().General.ScaleKeys.Increase; got != want || a.keyRec.ID != "" {
		t.Fatalf("saved %q, want %q, recorder %+v", got, want, a.keyRec)
	}
	press(ui.Cmd, ui.KeyEqual)
	press(ui.Cmd|ui.Shift, ui.KeyEqual)
	press(ui.Cmd|ui.Alt, ui.KeyU)
	if a.prefs.Appearance.Scale != 1.05 {
		t.Fatalf("only the chosen key should work, got %g", a.prefs.Appearance.Scale)
	}
	key := a.shortcutsSettingsModel().ScaleKeys[0].Key
	if !slices.Contains(a.sheetModel().Groups[2].Rows, sheetRowViewState{key.Text, key.Label}) {
		t.Fatal("the shortcut sheet did not follow the edit")
	}
	clickControl(t, tt, key.Label+" "+key.Text)
	press(0, ui.KeyBackspace)
	press(ui.Cmd|ui.Alt, ui.KeyU)
	press(ui.Cmd, ui.KeyEqual)
	press(ui.Cmd|ui.Shift, ui.KeyEqual)
	data, err := json.Marshal(a.settings.Get())
	if err != nil {
		t.Fatal(err)
	}
	reloaded, err := settings.Migrate(data)
	if err != nil || reloaded.General.ScaleKeys.Increase != "off" || a.prefs.Appearance.Scale != 1.05 {
		t.Fatalf("cleared key: %+v, scale %g, err %v", reloaded.General.ScaleKeys, a.prefs.Appearance.Scale, err)
	}
	clickControl(t, tt, "Restore default size shortcuts")
	press(ui.Cmd, ui.KeyEqual)
	if a.settings.Get().General.ScaleKeys != (settings.ScaleKeys{}) || a.prefs.Appearance.Scale != 1.1 {
		t.Fatalf("restore: %+v, scale %g", a.prefs.General.ScaleKeys, a.prefs.Appearance.Scale)
	}
}

// The Mac helper records the sides of modifiers. A window shortcut has
// no sides and must yield even to a binding on the opposite side.
func TestInterfaceSizeHelperKeys(t *testing.T) {
	a, fs, tt := newTestApp(t)
	a.hotkeys = proto.HotkeyStatus{Installed: true, Accessibility: true}
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Transcribe.Hotkeys = []settings.Hotkey{{Keys: "RightControl+U", Trigger: settings.TriggerTap}}
	})
	answers := []string{"LeftControl+U", "RightOption+LeftControl+U"}
	fs.handlers[proto.MethodHotkeyRecord] = func(json.RawMessage) (any, error) {
		if len(answers) == 0 {
			return nil, proto.Errorf(proto.CodeTimeout, "Recording timed out")
		}
		key := answers[0]
		answers = answers[1:]
		return proto.HotkeyRecordResult{Keys: key}, nil
	}
	tt.SetSize(windowWidth, 2800)
	a.navigate("/settings/shortcuts")
	frames(tt)
	clickControl(t, tt, "Increase interface size ⌘+")
	frames(tt)
	tt.Key(ui.Alt|ui.Ctrl, ui.KeyU)
	frames(tt)
	if got := a.settings.Get().General.ScaleKeys.Increase; got != "Control+Option+U" || a.prefs.Appearance.Scale != 1.05 {
		t.Fatalf("helper recorded %q, scale %g", got, a.prefs.Appearance.Scale)
	}
}

func TestInterfaceSizeYieldsToHotkeys(t *testing.T) {
	a, tt, _ := shortcutsTester(t)
	keys := func(mods ui.Modifiers, key ui.Key) settings.Hotkey {
		name, _ := pressedKeys(ui.InputEvent{Mods: mods, Key: key})
		return settings.Hotkey{Keys: name, Trigger: settings.TriggerTap}
	}
	minus := keys(ui.Cmd, ui.KeyMinus)
	plus := keys(ui.Cmd|ui.Shift, ui.KeyEqual)
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Transcribe.Hotkeys = []settings.Hotkey{minus, plus}
	})
	frames(tt)
	tt.Key(ui.Cmd, ui.KeyMinus)
	frames(tt)
	tt.Key(ui.Cmd|ui.Shift, ui.KeyEqual)
	frames(tt)
	if a.prefs.Appearance.Scale != 1 || a.shortcutsSettingsModel().ScaleKeys[1].Problem != "Used by Transcribe" {
		t.Fatalf("existing bindings: %g, %+v", a.prefs.Appearance.Scale, a.scaleShortcuts())
	}
	tt.Key(ui.Cmd, ui.KeyEqual)
	frames(tt)
	if a.prefs.Appearance.Scale != 1.05 {
		t.Fatal("the free unshifted key should still work")
	}
	custom := keys(ui.Cmd|ui.Alt, ui.KeyU)
	a.saveScaleKey(scaleReset, custom.Keys)
	a.updateSettings(func(s *settings.Settings) {
		s.Features.SGLive.On = true
		s.Features.SGLive.StopShortcut = custom
	})
	frames(tt)
	tt.Key(ui.Cmd|ui.Alt, ui.KeyU)
	frames(tt)
	if a.prefs.Appearance.Scale != 1.05 || a.prefs.Features.SGLive.StopShortcut != custom ||
		a.shortcutsSettingsModel().ScaleKeys[2].Problem == "" || len(a.sheetModel().Groups[2].Rows) != 1 {
		t.Fatalf("SGLive stop should win: %g, %+v", a.prefs.Appearance.Scale, a.scaleShortcuts())
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.SGLive.StopShortcut = settings.Hotkey{} })
	frames(tt)
	tt.Key(ui.Cmd|ui.Alt, ui.KeyU)
	frames(tt)
	if a.prefs.Appearance.Scale != 1 {
		t.Fatal("the custom key should resume when SGLive releases it")
	}
}

// Keys that cannot be a shortcut's are refused: the old ones stay, the
// button says why for a while and goes on listening.
func TestKeyRecorderRefuses(t *testing.T) {
	a, tt, later := shortcutsTester(t)
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Translate.Hotkeys = []settings.Hotkey{{Keys: "Control+Option+T", Trigger: settings.TriggerDouble}}
	})
	clickControl(t, tt, "Save a note Right ⌘")
	for _, press := range []struct {
		mods ui.Modifiers
		key  ui.Key
		says string
	}{
		{ui.Ctrl | ui.Alt, ui.KeyT, "Used by Translate"}, // pressed twice, but a key is one feature's
		{ui.Super, ui.KeySpace, "Used by macOS"},
		{0, ui.KeyA, "Add ⌃, ⌥, ⇧ or ⌘"},
		{0, ui.KeyContextMenu, "Can’t use that key"},
	} {
		tt.Key(press.mods, press.key)
		frames(tt)
		if noteKeys(a) != settings.DefaultNote || a.keyRec.ID != "note/0" || !hasExact(tt, press.says) {
			t.Fatalf("%s: saved %q, %+v, %q", press.says, noteKeys(a), a.keyRec, tt.Texts())
		}
		later(refusalShows)
		if !hasExact(tt, "Type shortcut…") {
			t.Fatalf("%s stays: %q", press.says, tt.Texts())
		}
	}
	tt.Key(0, ui.KeyEscape)
	frames(tt)
	if noteKeys(a) != settings.DefaultNote || a.keyRec.ID != "" {
		t.Fatalf("Escape: saved %q, %+v", noteKeys(a), a.keyRec)
	}
}

// Keys another app of the family has are refused under its name.
func TestKeyRecorderNamesTheOtherApp(t *testing.T) {
	a, tt, _ := shortcutsTester(t)
	conflictPeers(t, a)
	a.scPrompt = nil
	frames(tt)
	clickControl(t, tt, "Save a note Right ⌘")
	tt.Key(ui.Ctrl|ui.Alt, ui.KeyK)
	frames(tt)
	if noteKeys(a) != settings.DefaultNote || a.keyRec.ID != "note/0" || !hasExact(tt, "Used by Auralink") {
		t.Fatalf("saved %q, %+v, %q", noteKeys(a), a.keyRec, tt.Texts())
	}
}

// Every way out ends the recording and keeps the keys; Delete clears them.
func TestKeyRecorderLeaves(t *testing.T) {
	for name, leave := range map[string]func(a *app, tt *ui.Tester, later func(time.Duration)){
		"timeout":     func(_ *app, _ *ui.Tester, later func(time.Duration)) { later(keysTimeout) },
		"other page":  func(a *app, _ *ui.Tester, _ func(time.Duration)) { a.navigate("/home") },
		"its button":  func(_ *app, tt *ui.Tester, _ func(time.Duration)) { _ = tt.Click("Type shortcut…") },
		"another key": func(_ *app, tt *ui.Tester, _ func(time.Duration)) { _ = tt.Click("Second keys and press style") },
	} {
		a, tt, later := shortcutsTester(t)
		clickControl(t, tt, "Save a note Right ⌘")
		leave(a, tt, later)
		frames(tt)
		if a.keyRec.ID != "" || noteKeys(a) != settings.DefaultNote {
			t.Errorf("%s: %+v, saved %q", name, a.keyRec, noteKeys(a))
		}
	}
	a, tt, _ := shortcutsTester(t)
	clickControl(t, tt, "Save a note Right ⌘")
	tt.Key(0, ui.KeyBackspace)
	frames(tt)
	if noteKeys(a) != "" || a.keyRec.ID != "" || !hasExact(tt, "Not set") {
		t.Errorf("Delete: saved %q, %+v", noteKeys(a), a.keyRec)
	}
}

// Cancel's keys are taken only while a session records, so Escape is one.
func TestKeyRecorderCancelTakesEscape(t *testing.T) {
	a, tt, _ := shortcutsTester(t)
	a.updateSettings(func(s *settings.Settings) { s.Features.Cancel = settings.Hotkey{} })
	frames(tt)
	clickControl(t, tt, "Cancel Not set")
	tt.Key(0, ui.KeyEscape)
	frames(tt)
	if keys := a.lib.settings.Get().Features.Cancel.Keys; keys != "Escape" {
		t.Errorf("saved %q", keys)
	}
}

// The helper records: Voxt's shortcuts pause first, go on once it is over,
// and one that was on its way starts nothing.
func TestKeyRecorderHelper(t *testing.T) {
	a, fs, tt := newTestApp(t)
	answers := []proto.HotkeyRecordResult{{Keys: settings.DefaultTranscribe}, {Keys: "RightOption+Space"}}
	var calls []string
	fs.handlers[proto.MethodHotkeyPause] = func(raw json.RawMessage) (any, error) {
		var p proto.HotkeyPauseParams
		if err := json.Unmarshal(raw, &p); err != nil {
			return nil, err
		}
		calls = append(calls, map[bool]string{true: "pause", false: "resume"}[p.Paused])
		if p.Sequence != a.keyRec.sequence {
			t.Errorf("sequence %d, want %d", p.Sequence, a.keyRec.sequence)
		}
		return proto.Empty{}, nil
	}
	fs.handlers[proto.MethodHotkeyRecord] = func(json.RawMessage) (any, error) {
		calls = append(calls, "record")
		a.hotkeyFired(proto.HotkeyEventParams{Binding: hotkey.ID(hotkey.Transcribe, 0), Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Front: selfFront()})
		if a.sess.ID != "" {
			t.Error("a shortcut started a session while keys are recorded")
		}
		if len(answers) == 0 {
			return nil, proto.Errorf(proto.CodeTimeout, "Recording timed out")
		}
		answer := answers[0]
		answers = answers[1:]
		return answer, nil
	}
	fs.handlers[proto.MethodHotkeyCancelRecord] = func(json.RawMessage) (any, error) { return proto.Empty{}, nil }
	a.hotkeys = proto.HotkeyStatus{Installed: true, Accessibility: true}
	tt.SetSize(windowWidth, 2800)
	a.navigate("/settings/shortcuts")
	frames(tt)
	clickControl(t, tt, "Save a note Right ⌘")
	frames(tt)
	if got := strings.Join(calls, " "); got != "pause record record resume" || noteKeys(a) != "RightOption+Space" {
		t.Errorf("calls %q, saved %q", got, noteKeys(a))
	}
}

// A side button the helper hears is saved, shows by its name and goes to the
// helper as its number.
func TestTranscribeMouseButton(t *testing.T) {
	a, fs, tt := newTestApp(t)
	fs.handlers[proto.MethodHotkeyRecord] = func(json.RawMessage) (any, error) {
		return proto.HotkeyRecordResult{Keys: "Mouse4"}, nil
	}
	a.hotkeys = proto.HotkeyStatus{Installed: true, Accessibility: true}
	a.navigate("/settings/shortcuts")
	frames(tt)
	clickControl(t, tt, "Transcribe Right ⌥")
	frames(tt)
	if b, _ := json.Marshal(a.hotkeyPlan().Bindings[0]); string(b) != `{"id":"transcribe/0","modifiers":{},"button":3,"behavior":"tap"}` {
		t.Errorf("sent the helper %s", b)
	}
	if !slices.Contains(tt.AccessLabels(), "Transcribe Mouse button 4") {
		t.Errorf("the page does not name the button: %q", tt.AccessLabels())
	}
}

// After clearing the Vocode shortcut, choose new keys and a press style.
func TestTaskCustomShortcut(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	a.updateSettings(func(s *settings.Settings) { s.Features.Task = settings.Hotkey{} })
	tt.SetSize(windowWidth, 2800)
	a.navigate("/settings/shortcuts")
	frames(tt)
	clickControl(t, tt, "Vocode Not set")
	tt.Key(ui.Ctrl|ui.Shift|ui.Super, ui.KeyK)
	frames(tt)
	a.setShortcutTrigger("task/0", 2)
	if task := a.settings.Get().Features.Task; task != (settings.Hotkey{Keys: "Control+Shift+Command+K", Trigger: settings.TriggerLong}) {
		t.Errorf("saved %+v", task)
	}
}

// Without Accessibility the helper hears nothing, so the window does.
func TestKeyRecorderNoAccessibility(t *testing.T) {
	a, fs, tt := newTestApp(t)
	fs.handlers[proto.MethodHotkeyRecord] = func(json.RawMessage) (any, error) {
		return nil, proto.Errorf(proto.CodePermissionDenied, "Accessibility is required")
	}
	a.hotkeys = proto.HotkeyStatus{Installed: true, Accessibility: true}
	tt.SetSize(windowWidth, 2800)
	a.navigate("/settings/shortcuts")
	frames(tt)
	clickControl(t, tt, "Save a note Right ⌘")
	tt.Key(ui.Alt, ui.KeySpace)
	frames(tt)
	if noteKeys(a) != "Option+Space" {
		t.Errorf("saved %q, %+v", noteKeys(a), a.keyRec)
	}
}

// Second keys and press style: another shortcut, its press style, removal.
func TestSecondKeys(t *testing.T) {
	a, tt, _ := shortcutsTester(t)
	saved := func() []settings.Hotkey { return a.lib.settings.Get().Features.Transcribe.Hotkeys }
	click(t, tt, "Second keys and press style")
	clickControl(t, tt, "Add a shortcut: Transcribe")
	if len(saved()) != 1 || a.keyRec.ID == "" {
		t.Fatalf("saved before a key: %+v, %+v", saved(), a.keyRec)
	}
	tt.Key(ui.Ctrl|ui.Alt, ui.KeyK)
	frames(tt)
	if hs := saved(); len(hs) != 2 || hs[1] != (settings.Hotkey{Keys: "Control+Option+K", Trigger: settings.TriggerTap}) {
		t.Fatalf("added %+v", hs)
	}
	click(t, tt, "Double tap") // the first one's
	if hs := saved(); hs[0].Trigger != settings.TriggerDouble {
		t.Fatalf("trigger %+v", hs)
	}
	click(t, tt, "Remove shortcut 1")
	if hs := saved(); len(hs) != 1 || hs[0].Keys != "Control+Option+K" {
		t.Fatalf("after remove %+v", hs)
	}
}

func TestKeyRecorderUIInputEquivalence(t *testing.T) {
	modifiers := []struct {
		flag ui.Modifiers
		name string
	}{{ui.Ctrl, "Control"}, {ui.Alt, "Option"}, {ui.Shift, "Shift"}, {ui.Super, "Command"}}
	checks := 0
	for key, keyName := range uiKeyNames {
		for bits := 0; bits < 1<<len(modifiers); bits++ {
			event := ui.InputEvent{Key: key}
			var parts []string
			for index, modifier := range modifiers {
				if bits&(1<<index) != 0 {
					event.Mods |= modifier.flag
					parts = append(parts, modifier.name)
				}
			}
			joined := strings.Join(append(parts, keyName), "+")
			chord, err := hotkey.Parse(joined)
			if err != nil {
				t.Fatalf("Parse(%q): %v", joined, err)
			}
			got, ok := pressedKeys(event)
			if !ok || got != chord.String() {
				t.Fatalf("pressedKeys(%+v) = %q, %v; Parse(%q).String() = %q", event, got, ok, joined, chord.String())
			}
			checks++
		}
	}
	for _, event := range []ui.InputEvent{
		{Key: ui.KeyContextMenu, PhysicalKey: ui.KeyK},
		{Key: ui.KeyK, PhysicalKey: ui.KeyUnknown},
	} {
		got, ok := pressedKeys(event)
		if !ok || got != "K" {
			t.Fatalf("physical-key fallback (%+v) = %q, %v", event, got, ok)
		}
		checks++
	}
	if got, ok := pressedKeys(ui.InputEvent{Key: ui.KeyContextMenu, PhysicalKey: ui.KeyUnknown}); ok || got != "" {
		t.Fatalf("unknown key = %q, %v", got, ok)
	}
	checks++
	t.Logf("%d UI-input checks matched hotkey.Parse canonicalization", checks)
}

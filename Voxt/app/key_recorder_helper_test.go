package main

import (
	"encoding/json"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func trHelperTester(t *testing.T, setup func(*fakeSupervisor)) (*app, *ui.Tester) {
	t.Helper()
	a, fs, tt := newTestApp(t)
	if setup != nil {
		setup(fs)
	}
	a.hotkeys = proto.HotkeyStatus{Installed: true, Accessibility: true}
	tt.SetSize(windowWidth, 2400)
	a.navigate("/transcribe")
	frames(tt)
	return a, tt
}

// TestKeyRecorderHelper: hotkey.record returns a chord; it is saved and shown.
func TestKeyRecorderHelper(t *testing.T) {
	a, tt := trHelperTester(t, func(fs *fakeSupervisor) {
		fs.handlers[proto.MethodHotkeyRecord] = func(json.RawMessage) (any, error) {
			return proto.HotkeyRecordResult{Keys: "RightOption+Space"}, nil
		}
		fs.handlers[proto.MethodHotkeyCancelRecord] = func(json.RawMessage) (any, error) {
			return proto.Empty{}, nil
		}
	})
	saved := func() string { return a.lib.settings.Get().Features.Transcribe.Hotkeys[0].Keys }
	if err := tt.ClickControl("Keys of shortcut 1"); err != nil {
		t.Fatal(err)
	}
	click(t, tt, "Custom…")
	for i := 0; i < 30 && saved() != "RightOption+Space"; i++ {
		frames(tt)
	}
	if saved() != "RightOption+Space" || !hasExact(tt, "Right ⌥ Space") {
		t.Fatalf("helper record: saved %q, texts %q", saved(), tt.Texts())
	}
}

// TestKeyRecorderNoAccessibility: permission_denied shows the notice.
func TestKeyRecorderNoAccessibility(t *testing.T) {
	a, tt := trHelperTester(t, func(fs *fakeSupervisor) {
		fs.handlers[proto.MethodHotkeyRecord] = func(json.RawMessage) (any, error) {
			return nil, proto.Errorf(proto.CodePermissionDenied, "Accessibility is required")
		}
	})
	a.hotkeys.Accessibility = true
	if err := tt.ClickControl("Keys of shortcut 1"); err != nil {
		t.Fatal(err)
	}
	click(t, tt, "Custom…")
	for i := 0; i < 20; i++ {
		frames(tt)
	}
	if !has(tt, "Recording a shortcut needs Accessibility access.") || !has(tt, "Open Permissions") {
		t.Errorf("expected accessibility notice, got %q", tt.Texts())
	}
}

// TestKeyRecorderTimeout: timeout leaves the saved keys unchanged.
func TestKeyRecorderTimeout(t *testing.T) {
	a, tt := trHelperTester(t, func(fs *fakeSupervisor) {
		fs.handlers[proto.MethodHotkeyRecord] = func(json.RawMessage) (any, error) {
			return nil, proto.Errorf(proto.CodeTimeout, "Recording timed out")
		}
	})
	h := settings.Hotkey{Keys: "Fn+F5", Trigger: settings.TriggerTap}
	a.setHotkeys(hotkey.Transcribe, false, func(hs []settings.Hotkey) []settings.Hotkey {
		if len(hs) > 0 {
			hs[0] = h
		}
		return hs
	})
	saved := func() string { return a.lib.settings.Get().Features.Transcribe.Hotkeys[0].Keys }
	if err := tt.ClickControl("Keys of shortcut 1"); err != nil {
		t.Fatal(err)
	}
	click(t, tt, "Custom…")
	for i := 0; i < 25; i++ {
		frames(tt)
	}
	if saved() != "Fn+F5" {
		t.Fatalf("timeout changed keys: %q", saved())
	}
}

// TestKeyRecorderCancelOnBlur: leaving the field cancels hotkey.record while
// a helper capture is still in flight (helperCall is synchronous in view tests,
// so we mark recorderActive as the UI would during a live capture).
func TestKeyRecorderCancelOnBlur(t *testing.T) {
	cancelled := false
	a, tt := trHelperTester(t, func(fs *fakeSupervisor) {
		fs.handlers[proto.MethodHotkeyCancelRecord] = func(json.RawMessage) (any, error) {
			cancelled = true
			return proto.Empty{}, nil
		}
	})
	if err := tt.ClickControl("Keys of shortcut 1"); err != nil {
		t.Fatal(err)
	}
	click(t, tt, "Custom…")
	if err := tt.ClickControl("Custom keys of shortcut 1"); err != nil {
		t.Fatal(err)
	}
	a.recorderActive = true
	click(t, tt, "Add a shortcut")
	for i := 0; i < 15; i++ {
		frames(tt)
	}
	if !cancelled {
		t.Error("hotkey.cancelRecord was not sent")
	}
}

// TestKeyRecorderTapPaused: while the field records, the shortcuts are
// off and the helper, as the Swift one does with no bindings, removes its
// tap. That is not a missing Accessibility: the page keeps the tap as
// installed, so no "Without Accessibility" notice comes up beside the
// field (11-09: it did, and its Open Permissions went with it as soon as
// the field lost the focus); once the field lets go, the tap is back.
func TestKeyRecorderTapPaused(t *testing.T) {
	var fake *fakeSupervisor
	a, tt := trHelperTester(t, func(fs *fakeSupervisor) {
		fake = fs
		fs.handlers[proto.MethodHotkeyConfigure] = func(raw json.RawMessage) (any, error) {
			var p proto.HotkeyConfigureParams
			json.Unmarshal(raw, &p)
			return proto.HotkeyStatus{Installed: len(p.Bindings) > 0 || p.Cancel != nil, Accessibility: true}, nil
		}
		fs.handlers[proto.MethodHotkeyRecord] = func(json.RawMessage) (any, error) {
			return nil, proto.Errorf(proto.CodeTimeout, "Recording timed out")
		}
		fs.handlers[proto.MethodHotkeyCancelRecord] = func(json.RawMessage) (any, error) { return proto.Empty{}, nil }
	})
	notice := "Without Accessibility, only shortcuts like ⌃⌥Space work. fn, single modifiers, double taps and long presses need it."
	lastBindings := func() int {
		fake.mu.Lock()
		defer fake.mu.Unlock()
		for i := len(fake.calls) - 1; i >= 0; i-- {
			if fake.calls[i].Method == proto.MethodHotkeyConfigure {
				var p proto.HotkeyConfigureParams
				json.Unmarshal(fake.calls[i].Params, &p)
				return len(p.Bindings)
			}
		}
		return -1
	}
	if err := tt.ClickControl("Keys of shortcut 1"); err != nil {
		t.Fatal(err)
	}
	click(t, tt, "Custom…")
	for i := 0; i < 20; i++ {
		frames(tt)
	}
	if !a.keysListening || lastBindings() != 0 {
		t.Fatalf("the field records: listening %v, last hotkey.configure with %d bindings", a.keysListening, lastBindings())
	}
	if !a.hotkeys.Installed || has(tt, notice) {
		t.Errorf("while the field records: installed %v, notice %v", a.hotkeys.Installed, has(tt, notice))
	}
	click(t, tt, "Add a shortcut") // the field lets go
	for i := 0; i < 20; i++ {
		frames(tt)
	}
	if a.keysListening || lastBindings() == 0 || !a.hotkeys.Installed || has(tt, notice) {
		t.Errorf("after the field: listening %v, %d bindings, installed %v, notice %v", a.keysListening, lastBindings(), a.hotkeys.Installed, has(tt, notice))
	}
}

// A key alone is not saved, in the window's recorder and in the helper's,
// and the field says why; the same key with a modifier is. Cancel's row
// takes a key alone (11-24: Delete, pressed to clear the field, was saved
// and started a dictation in every app).
func TestKeyRecorderRefusesAKeyAlone(t *testing.T) {
	a, _, _ := newTestApp(t)
	var saved []string
	save := func(keys string) { saved = append(saved, keys) }
	var row keyRow
	a.recordFeatureKeys(&row, ui.InputEvent{Kind: ui.InputKeyDown, Key: ui.KeyBackspace, PhysicalKey: ui.KeyBackspace}, save)
	a.saveShortcutRecorderKeys("Space", &row, save)
	if len(saved) != 0 || !row.refused {
		t.Fatalf("a key alone: saved %q, refused %v", saved, row.refused)
	}
	a.recordFeatureKeys(&row, ui.InputEvent{Kind: ui.InputKeyDown, Key: ui.KeyBackspace, PhysicalKey: ui.KeyBackspace, Mods: ui.Alt}, save)
	if len(saved) != 1 || saved[0] != "Option+Delete" || row.refused {
		t.Fatalf("with a modifier: saved %q, refused %v", saved, row.refused)
	}
	cancel := keyRow{allowBare: true}
	a.saveShortcutRecorderKeys("Delete", &cancel, save)
	if len(saved) != 2 || saved[1] != "Delete" {
		t.Fatalf("Cancel's row: saved %q", saved)
	}

	b, tt := trHelperTester(t, func(fs *fakeSupervisor) {
		fs.handlers[proto.MethodHotkeyRecord] = func(json.RawMessage) (any, error) {
			return proto.HotkeyRecordResult{Keys: "Delete"}, nil
		}
	})
	var helperRow keyRow
	b.beginHotkeyRecord(&helperRow, save)
	frames(tt)
	if len(saved) != 2 || !helperRow.refused {
		t.Fatalf("the helper's Delete: saved %q, refused %v", saved, helperRow.refused)
	}
}

// Typed shortcuts must follow the same policy as recorded shortcuts.
func TestTypedKeysRefuseBareKeys(t *testing.T) {
	a, _, _ := newTestApp(t)
	for _, keys := range []string{"Delete", "Space", "A", "Return", "ForwardDelete", "Option+Delete", "Fn", "F5", "Mouse4"} {
		for _, allowBare := range []bool{false, true} {
			row := keyRow{text: keys, edited: true, allowBare: allowBare}
			chord, err := hotkey.Parse(keys)
			if err != nil {
				t.Fatal(err)
			}
			want := allowBare || !hotkey.Refused(chord)
			saved := false
			state := a.saveTypedShortcutKeys(&row, func(string) { saved = true })
			feature := buildFeatureCustomKeysViewState(i18n.CurrentTranslator(), keyRow{text: keys, allowBare: allowBare})
			if saved != want || state.Valid != want || feature.Parsed != want {
				t.Errorf("%s, cancel=%v: saved=%v valid=%v feature=%v, want %v", keys, allowBare, saved, state.Valid, feature.Parsed, want)
			}
			if !want && (state.ErrorText == "" || feature.ErrorText == "" || !row.edited) {
				t.Errorf("refused %s must remain editable and explain why", keys)
			}
		}
	}
}

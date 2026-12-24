package main

import (
	"slices"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestKeyRecorder: Custom… takes the keys as they are pressed, with the
// app's shortcuts off meanwhile; the keys are saved at once, show as
// macOS writes them, and still do once the page opens again. A key the
// grammar has no name for is refused; Tab moves the focus on.
func TestKeyRecorder(t *testing.T) {
	a, tt := trTester(t)
	saved := func() string { return a.lib.settings.Get().Features.Transcribe.Hotkeys[0].Keys }
	if err := tt.ClickControl("Keys of shortcut 1"); err != nil {
		t.Fatal(err)
	}
	click(t, tt, "Custom…")
	if !tt.Focused("Custom keys of shortcut 1") || !a.keysListening {
		t.Fatalf("the recorder has no focus (%v) or the shortcuts stay on (%v)", tt.Focused("Custom keys of shortcut 1"), a.keysListening)
	}
	if p := a.hotkeyPlan(); len(p.Bindings) == 0 {
		t.Fatal("the settings' plan is empty") // only what is sent is
	}

	tt.Key(ui.Alt, ui.KeySpace)
	frames(tt)
	if saved() != "Option+Space" || !hasExact(tt, "⌥Space") {
		t.Fatalf("pressed ⌥Space: saved %q, shown %q", saved(), tt.Texts())
	}
	tt.Key(ui.Ctrl|ui.Shift|ui.Super, ui.KeyK)
	frames(tt)
	if saved() != "Control+Shift+Command+K" || !hasExact(tt, "⌃⇧⌘K") {
		t.Fatalf("pressed ⌃⇧⌘K: saved %q", saved())
	}

	tt.Key(0, ui.KeyContextMenu)
	frames(tt)
	if saved() != "Control+Shift+Command+K" || !has(tt, "Voxt cannot use that key. Press another, or type the keys instead.") {
		t.Errorf("an unknown key: saved %q, %q", saved(), tt.Texts())
	}
	tt.Key(0, ui.KeyTab)
	frames(tt)
	if saved() != "Control+Shift+Command+K" || tt.Focused("Custom keys of shortcut 1") {
		t.Errorf("Tab was recorded (%q) or kept the focus", saved())
	}
	if a.keysListening {
		t.Error("the shortcuts stay off after the recorder lost the focus")
	}

	a.navigate("/translate")
	a.navigate("/transcribe")
	if !hasExact(tt, "⌃⇧⌘K") {
		t.Errorf("opened again: %q", tt.Texts())
	}
}

// A rejected bare key must not mask a later unknown key or outlive focus.
func TestKeyRecorderWarningClears(t *testing.T) {
	for _, feature := range []bool{false, true} {
		name := "shared"
		if feature {
			name = "feature"
		}
		t.Run(name, func(t *testing.T) {
			a, _, _ := newTestApp(t)
			row := keyRow{text: "Option+Space"}
			saved := 0
			save := func(string) { saved++ }
			tester := ui.NewTester(func(c *ui.Context) {
				ui.Column(c).Fill().Children(func() {
					if feature {
						state := buildFeatureCustomKeysViewState(i18n.CurrentTranslator(), row)
						featureKeyRecorder(c, &row, "Shortcut", &state, false, a, save)
					} else {
						state := buildKeyRecorderViewState(i18n.CurrentTranslator(), false, row.text)
						keyRecorder(c, &row, "Shortcut", save, state, a)
					}
					ui.Button(c.Key("leave"), "Leave")
				})
			}, 800, 400)
			frames(tester)
			const bareWarning = "A single key would be taken from every app."
			tester.Key(0, ui.KeyBackspace)
			frames(tester)
			if !row.refused || !has(tester, bareWarning) {
				t.Fatal("bare key was not rejected")
			}
			tester.Key(0, ui.KeyContextMenu)
			frames(tester)
			if row.refused || !row.unknown || has(tester, bareWarning) || !has(tester, "Voxt cannot use that key.") {
				t.Errorf("old warning masks unknown key: refused=%v unknown=%v texts=%q", row.refused, row.unknown, tester.Texts())
			}
			tester.Key(0, ui.KeyBackspace)
			frames(tester)
			if !row.refused {
				t.Fatal("second bare key was not rejected")
			}
			click(t, tester, "Leave")
			if row.refused || has(tester, bareWarning) {
				t.Error("bare-key warning survived losing focus")
			}
			row.refused, row.recFocused = true, false // a helper result arriving after focus left
			frames(tester)
			if row.refused || has(tester, bareWarning) {
				t.Error("late rejection remained visible outside the recorder")
			}
			if saved != 0 || row.text != "Option+Space" {
				t.Error("rejected keys changed the saved shortcut")
			}
		})
	}
}

// TestKeyRecorderHidden: the shortcuts come back when the page with the
// focused recorder goes away.
func TestKeyRecorderHidden(t *testing.T) {
	a, tt := trTester(t)
	row := &a.fui(hotkey.Transcribe).rows[0]
	row.sel = "Custom…"
	row.custom = true
	frames(tt)
	if !a.keysListening {
		t.Fatal("not listening")
	}
	a.navigate("/home")
	frames(tt)
	if a.keysListening {
		t.Error("the shortcuts stay off on Home")
	}
}

// TestCancelKeysEsc: Cancel transcription's select offers Esc, by its
// name, and shows it so once chosen.
func TestCancelKeysEsc(t *testing.T) {
	a, tt := trTester(t)
	click(t, tt, "Keys to cancel recording")
	click(t, tt, "Off")
	if k := a.lib.settings.Get().Features.Cancel.Keys; k != "" {
		t.Fatalf("turned off: %q", k)
	}
	opts, byLabel := keyOptionsFor(i18n.CurrentTranslator(), "", true, settings.DefaultCancel)
	if i := slices.Index(opts, "Esc"); i != 1 || byLabel["Esc"] != "Escape" {
		t.Fatalf("options %q", opts)
	}
	click(t, tt, "Keys to cancel recording")
	click(t, tt, "Esc")
	frames(tt)
	if k := a.lib.settings.Get().Features.Cancel.Keys; k != "Escape" || a.fui(hotkey.Transcribe).cancel.sel != "Esc" || !hasExact(tt, "Esc") {
		t.Errorf("chose Esc: saved %q, shown %q", k, a.fui(hotkey.Transcribe).cancel.sel)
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

func openTaskShortcutRecorder(t *testing.T) (*app, *ui.Tester) {
	t.Helper()
	a, tt, _ := newTasksApp(t)
	tt.SetFocused(true)
	a.navigate(tasksSettingsPath)
	frames(tt)
	if err := tt.ClickControl("Keys to speak a task"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if !hasExact(tt, "Custom…") {
		t.Fatal("missing Custom shortcut option")
	}
	// Select the last entry without depending on popup coordinates or font metrics.
	tt.Key(0, ui.KeyEnd)
	frames(tt)
	tt.Key(0, ui.KeyEnter)
	frames(tt)
	if a.shownPath() != tasksSettingsPath || !a.settingsForm.taskShortcut.custom {
		t.Fatalf("custom recorder did not open on %s", a.shownPath())
	}
	return a, tt
}

func TestTaskCustomShortcut(t *testing.T) {
	a, tt := openTaskShortcutRecorder(t)
	if !a.keysListening {
		t.Fatal("task shortcut recorder did not take focus")
	}
	tt.Key(0, ui.KeyA)
	frames(tt)
	if !a.keysListening || a.settings.Get().Features.Task.Keys != "" {
		t.Fatal("invalid key closed the recorder or changed the shortcut")
	}
	tt.Key(ui.Ctrl|ui.Shift|ui.Super, ui.KeyK)
	frames(tt)
	saved := func() string { return a.settings.Get().Features.Task.Keys }
	if saved() != "Control+Shift+Command+K" {
		t.Fatalf("recorded %q", saved())
	}
	for _, mode := range []struct{ label, trigger string }{
		{"Double tap", settings.TriggerDouble}, {"Tap", settings.TriggerTap}, {"Long press", settings.TriggerLong},
	} {
		click(t, tt, mode.label)
		if got := a.settings.Get().Features.Task.Trigger; got != mode.trigger {
			t.Fatalf("%s saved %q", mode.label, got)
		}
	}
	for _, revisit := range []bool{false, true} {
		if revisit {
			a.navigate("/history")
			frames(tt)
			a.navigate("/settings/tasks")
			frames(tt)
		}
		tt.Key(ui.Ctrl|ui.Shift|ui.Super, ui.KeyJ)
		frames(tt)
		if saved() != "Control+Shift+Command+K" || a.keysListening || a.settingsForm.taskShortcut.custom {
			t.Fatalf("recorder stayed active after save (revisited=%v): keys=%q listening=%v", revisit, saved(), a.keysListening)
		}
	}
	if err := tt.ClickControl("Keys to speak a task"); err != nil {
		t.Fatal(err)
	}
	tt.Key(0, ui.KeyHome)
	frames(tt)
	tt.Key(0, ui.KeyEnter)
	frames(tt)
	if saved() != "" || a.keysListening {
		t.Fatalf("Off left %q or recorder active", saved())
	}
}

func TestTaskTypedShortcut(t *testing.T) {
	a, tt := openTaskShortcutRecorder(t)
	click(t, tt, "Type the keys instead")
	click(t, tt, "Custom keys to speak a task")
	tt.Type("Control+Option+K")
	frames(tt)
	tt.Key(0, ui.KeyEnter)
	frames(tt)
	if a.settings.Get().Features.Task.Keys != "Control+Option+K" || a.settingsForm.taskShortcut.custom || a.keysListening {
		t.Fatal("typed shortcut did not save and exit the editor")
	}
}

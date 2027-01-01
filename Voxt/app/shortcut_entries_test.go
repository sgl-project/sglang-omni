package main

import (
	"context"
	"slices"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

// TestEveryShortcutFeatureHasBothSettingsEntries checks the two places a user
// can find a feature's shortcut: Settings → Shortcuts and the feature's page.
func TestEveryShortcutFeatureHasBothSettingsEntries(t *testing.T) {
	previous := sgliveShipped
	sgliveShipped = func() bool { return true }
	t.Cleanup(func() { sgliveShipped = previous })
	features := []string{
		hotkey.Transcribe, hotkey.Translate, hotkey.Rewrite,
		hotkey.Note, hotkey.Meeting, hotkey.Task, hotkey.SGLive,
	}
	routes := map[string]string{
		hotkey.Transcribe: "/settings/transcribe",
		hotkey.Translate:  "/settings/translate",
		hotkey.Rewrite:    "/settings/rewrite",
		hotkey.Note:       "/notes",
		hotkey.Meeting:    "/settings/meetings",
		hotkey.Task:       tasksSettingsPath,
		hotkey.SGLive:     sglivePath,
	}
	for _, feature := range features {
		t.Run(feature, func(t *testing.T) {
			a, _, tt := newTestApp(t)
			tt.SetSize(windowWidth, 2800)
			a.updateSettings(func(s *settings.Settings) {
				s.Features.TasksOn = true
				s.Features.SGLive.On = true
				s.Features.Task = settings.Hotkey{Keys: "Control+Option+J", Trigger: settings.TriggerTap}
				s.Features.Meeting.Hotkeys = []settings.Hotkey{{Keys: "Control+Option+M", Trigger: settings.TriggerTap}}
			})
			model := a.shortcutsSettingsModel()
			var central *settingsShortcutRowViewState
			for i := range model.Rows {
				row := &model.Rows[i]
				if row.Feature == feature {
					central = row
					break
				}
			}
			if central == nil {
				t.Fatalf("%s has no row in Settings → Shortcuts", feature)
			}
			if feature == hotkey.Task && central.Title != "Vocode" {
				t.Errorf("Vocode's central shortcut name = %q, want the sidebar name Vocode", central.Title)
			}
			if central.Hint != "" {
				t.Errorf("%s alone has a hint in Settings → Shortcuts: %q", feature, central.Hint)
			}
			a.navigate(routes[feature])
			frames(tt)
			want := central.Key.Label + " " + central.Key.Text
			if feature != hotkey.SGLive {
				want = "Shortcut " + central.Key.Text
			}
			if !slices.Contains(tt.AccessLabels(), want) {
				t.Errorf("%s page has no direct shortcut recorder %q: %q", feature, want, tt.AccessLabels())
			}
			if feature != hotkey.SGLive {
				if !hasExact(tt, "Shortcut") {
					t.Errorf("%s page's shortcut row is not titled Shortcut: %q", feature, tt.Texts())
				}
				recorders := 0
				for _, label := range tt.AccessLabels() {
					if label == want {
						recorders++
					}
				}
				if recorders != 1 {
					t.Errorf("%s page has %d shortcut recorders %q, want one: %q", feature, recorders, want, tt.AccessLabels())
				}
			}
		})
	}
}

// TestShortcutRecorderSkipsHiddenSearchIndex: the global search's hidden
// feature pages must not take focus from the visible recorder.
func TestShortcutRecorderSkipsHiddenSearchIndex(t *testing.T) {
	a, tt, _ := shortcutsTester(t)
	a.settingsForm.search = "Shortcut"
	frames(tt)
	clickControl(t, tt, "Notes Right ⌘")
	if a.keyRec.ID != "note/0" || !tt.Focused("Notes Type shortcut…") {
		t.Errorf("the hidden search copy took the recorder: %+v, focused visible=%t", a.keyRec, tt.Focused("Notes Type shortcut…"))
	}
}

// TestNotesShortcutConflictAppearsOnce renders the one shortcut row and no
// legacy empty-page or over-the-notes duplicate of its warning.
func TestNotesShortcutConflictAppearsOnce(t *testing.T) {
	for _, withNotes := range []bool{false, true} {
		t.Run(map[bool]string{false: "empty", true: "with notes"}[withNotes], func(t *testing.T) {
			a, _, tt := newTestApp(t)
			tt.SetSize(windowWidth, 2800)
			a.prefs.Features.Transcribe.Hotkeys = []settings.Hotkey{{Keys: settings.DefaultNote, Trigger: settings.TriggerTap}}
			if withNotes {
				if err := a.lib.store.Notes().Put(context.Background(), store.Note{ID: "note-1", Text: "buy milk", CreatedAt: time.Now()}); err != nil {
					t.Fatal(err)
				}
			}
			a.navigate("/notes")
			frames(tt)
			problems := a.notesPageModel(time.Now()).Shortcut.Problems
			if len(problems) != 1 {
				t.Fatalf("shortcut problems = %q, want one conflict", problems)
			}
			warnings := 0
			for _, text := range tt.Texts() {
				if text == problems[0] {
					warnings++
				}
			}
			if warnings != 1 {
				t.Errorf("conflict warning appears %d times, want once: %q", warnings, tt.Texts())
			}
		})
	}
}

// TestFeatureShortcutEditUpdatesCentralShortcuts records on the feature page
// and reads the central page. Both must show the one saved value, with the
// one recorder's conflict check.
func TestFeatureShortcutEditUpdatesCentralShortcuts(t *testing.T) {
	a, tt := trTester(t)
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Translate.Hotkeys = []settings.Hotkey{{Keys: "Control+Option+T", Trigger: settings.TriggerTap}}
	})
	frames(tt)
	clickControl(t, tt, "Shortcut Right ⌥")
	tt.Key(ui.Ctrl|ui.Alt, ui.KeyK)
	frames(tt)
	if got := a.settings.Get().Features.Transcribe.Hotkeys[0].Keys; got != "Control+Option+K" {
		t.Fatalf("saved %q", got)
	}
	for _, row := range a.shortcutsSettingsModel().Rows {
		if row.Feature == hotkey.Transcribe && row.KeyText != "⌃⌥K" {
			t.Fatalf("central row after the feature-page edit = %q, want ⌃⌥K", row.KeyText)
		}
	}
	a.navigate("/settings/shortcuts")
	frames(tt)
	if !hasExact(tt, "⌃⌥K") {
		t.Fatalf("central page does not show the feature-page edit: %q", tt.Texts())
	}
	clickControl(t, tt, "Transcribe ⌃⌥K")
	tt.Key(ui.Ctrl|ui.Alt, ui.KeyT)
	frames(tt)
	if !hasExact(tt, "Used by Translate") {
		t.Fatalf("central conflict check after the feature-page edit: %q", tt.Texts())
	}
}

func TestVocodeDoubleTapHints(t *testing.T) {
	tr := i18n.NewTranslator("en")
	for _, tc := range []struct{ keys, stop, settingsStop string }{
		{"RightShift", "once", "Press once"},
		{"Control+Option+C", "twice again", "Double-tap again"},
	} {
		binding := settings.Hotkey{Keys: tc.keys, Trigger: settings.TriggerDouble}
		row := buildSettingsShortcutRow(tr, hotkey.Task, 0, &binding, nil, keyRecording{})
		if want := "Double-tap to record a task. " + tc.settingsStop + " to finish and review the draft."; row.Hint != want {
			t.Errorf("%s settings hint: %q, want %q", tc.keys, row.Hint, want)
		}
		page := buildTasksViewState(tr, tasksViewStateInput{Keys: tc.keys, Trigger: binding.Trigger})
		if want := "Press " + uitext.HotkeyTextFor(tr, tc.keys) + " twice to speak and " + tc.stop + " to stop, or type here."; page.Hint != want {
			t.Errorf("%s page hint: %q, want %q", tc.keys, page.Hint, want)
		}
	}
}

// TestShortcutsPageDesign holds the page as it was approved: every feature under its
// own name, one line for all of them on how to start and stop, no hint of one feature
// alone, one shortcut for SGLive, and the two other keys in a group of their own.
func TestShortcutsPageDesign(t *testing.T) {
	f := settings.Defaults().Features
	f.TasksOn, f.SGLive.On = true, true
	for locale, want := range map[string][2][]string{
		"en":      {{"Transcribe", "Translate", "Rewrite", "Notes", "Meetings", "Vocode", "SGLive"}, {"Paste the last result", "Cancel recording"}},
		"zh-Hans": {{"转录", "翻译", "改写", "笔记", "会议", "Vocode", "SGLive"}, {"粘贴最近结果", "取消录音"}},
	} {
		state := buildSettingsShortcutsViewState(i18n.NewTranslator(locale), settingsShortcutsStateInput{Features: f, AccessibilityInstalled: true})
		var got [2][]string
		for _, row := range state.Rows {
			group := 0
			if row.WhileRecording {
				group = 1
			}
			got[group] = append(got[group], row.Title)
			if row.Hint != "" {
				t.Errorf("%s: %s alone has a hint: %q", locale, row.Title, row.Hint)
			}
		}
		if !slices.Equal(got[0], want[0]) || !slices.Equal(got[1], want[1]) {
			t.Errorf("%s: rows %q, want %q", locale, got, want)
		}
		if !state.StartStop {
			t.Errorf("%s: the group does not say how to start and stop", locale)
		}
	}
	if tr := i18n.NewTranslator("zh-Hans"); tr.T("Press once to start, again to stop") != "按一次开始，再按一次结束" || tr.T("Features") != "功能" || tr.T("Other") != "其他" {
		t.Error("the words of the page changed")
	}

	f.Rewrite.Hotkeys = []settings.Hotkey{{Keys: "RightShift", Trigger: settings.TriggerLong}}
	state := buildSettingsShortcutsViewState(i18n.NewTranslator("en"), settingsShortcutsStateInput{Features: f, AccessibilityInstalled: true})
	if state.StartStop {
		t.Error("it says to press twice while one shortcut is held")
	}
}

// TestShortcutsPageShowsTheLine: the line and the two groups are on the page.
func TestShortcutsPageShowsTheLine(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2800)
	a.navigate("/settings/shortcuts")
	frames(tt)
	for _, text := range []string{"Features", "Press once to start, again to stop", "Other"} {
		if !hasExact(tt, text) {
			t.Errorf("no %q: %q", text, tt.Texts())
		}
	}
	if has(tt, "While you record") {
		t.Error("the earlier group title is back")
	}
}

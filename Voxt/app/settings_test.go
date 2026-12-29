package main

// Tests of the settings sections: Overlay style, Shortcuts, Experimental, General's
// other languages, and the dialog's size (Audio: settings_audio_test.go;
// the sidebar's automatic rail: shell_nav_test.go; the menu bar:
// tray_test.go).

import (
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

func TestSettingsSectionNavigation(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/general")
	if err := tt.ClickControl("Microphone and sound"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if a.shownPath() != "/settings/audio" || !has(tt, "Order of preference") {
		t.Fatalf("section: path %q, texts %q", a.shownPath(), firstTexts(tt))
	}
}

func TestOverlayStyleSettings(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/overlay")
	// wall 181: Overlay style is part of Appearance, one page with one theme.
	if p := a.setRouter.Path(); p != "/appearance" {
		t.Fatalf("/settings/overlay opened %q, want Appearance", p)
	}
	if !has(tt, i18n.T("Theme")) {
		t.Fatalf("Appearance's theme is not on the page with the overlay style: %q", firstTexts(tt))
	}
	for _, s := range settingsSections(settings.Features{TasksOn: true}) {
		if s.id == "overlay" {
			t.Fatal("Overlay style is still a section of its own")
		}
	}
	if !has(tt, "Recording bar") {
		t.Fatalf("section: %q", firstTexts(tt))
	}
	scrollSettingsToText(tt, "Position")
	click(t, tt, "Top")
	if o := a.settings.Get().Overlay; o.Position != "top" || o.Opacity != settings.DefaultOpacity || o.Margin != 96 || o.ShowTime {
		t.Fatalf("top: %+v", o)
	}
	// A slider's change goes to the overlay and the settings.
	a.settingsForm.ovStyle.opacity = 0.73
	a.overlayEdited()
	if o := a.settings.Get().Overlay; o.Opacity != 0.73 || o.Position != "top" {
		t.Fatalf("opacity: %+v", o)
	}
	// An alignment from the settings file is kept by later edits.
	a.updateSettings(func(s *settings.Settings) { s.Overlay.Align = settings.AlignLeft })
	a.settingsForm.ovStyle.showTime = false
	a.overlayEdited()
	if o := a.settings.Get().Overlay; o.Align != settings.AlignLeft {
		t.Errorf("align after Left and another edit: %q", o.Align)
	}
	// A change saved elsewhere reaches the form.
	a.updateSettings(func(s *settings.Settings) { s.Overlay.Radius = 8 })
	if a.settingsForm.ovStyle.radius != 8 {
		t.Errorf("form radius %v", a.settingsForm.ovStyle.radius)
	}
}

func TestShortcutsSettings(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/shortcuts")
	for _, s := range []string{"Transcribe", "Translate", "Rewrite", "Paste the last result", "Right ⌥ ⇧", "⌃⌥V"} {
		if !has(tt, s) {
			t.Errorf("no %q: %q", s, firstTexts(tt))
		}
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.Rewrite.Hotkeys = nil })
	if !has(tt, "Not set") {
		t.Error("a feature without shortcut")
	}
	// The rows name the keys as the OS writes them (uitext.HotkeyText); a click records others.
	pasteRow := "Paste the last result " + uitext.HotkeyText("Control+Option+V")
	scrollToText(tt, uitext.HotkeyText("Control+Option+V"))
	clickControl(t, tt, pasteRow)
	if a.keyRec.ID != "paste-last/0" {
		t.Fatalf("recording %+v", a.keyRec)
	}
}

// TestReturnFinishesSetting: that Return finishes a recording has no switch in
// the window; How it works lists one turned off in the settings file, and puts it back.
func TestReturnFinishesSetting(t *testing.T) {
	a, _, tt := newTestApp(t)
	if !a.settings.Get().Features.ReturnFinishes {
		t.Fatal("off by default")
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.ReturnFinishes = false })
	a.navigate("/settings/shortcuts")
	if has(tt, "Return finishes recording") {
		t.Fatalf("the retired switch shows: %q", firstTexts(tt))
	}
	tt.SetSize(windowWidth, 1600)
	a.navigate("/settings/how-it-works")
	a.lab.ui.changes = true
	clickControl(t, tt, "Put back: Return finishes recording: Off")
	if !a.settings.Get().Features.ReturnFinishes {
		t.Error("Put back did not turn it on")
	}
}

// TestStrictShortcutsSetting: Strict shortcuts is in the settings file only; How it works lists it once on, and puts it back.
func TestStrictShortcutsSetting(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) { s.Features.StrictShortcuts = true })
	a.navigate("/settings/shortcuts")
	if has(tt, "Strict shortcuts") {
		t.Fatalf("the retired switch shows: %q", firstTexts(tt))
	}
	tt.SetSize(windowWidth, 1600)
	a.navigate("/settings/how-it-works")
	a.lab.ui.changes = true
	clickControl(t, tt, "Put back: Strict shortcuts: On")
	if a.settings.Get().Features.StrictShortcuts {
		t.Error("Put back did not turn it off")
	}
}

// TestShortcutPreset: a preset gives its keys to the shortcuts the user
// did not change, fn's comes with Auralink's and macOS's warnings, and a
// preset with nothing left to change says so.
func TestShortcutPreset(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/shortcuts")
	const auralink = "Auralink uses fn too, so while it runs, both apps react to these keys."
	if !hasExact(tt, "Right ⌥ (default)") || has(tt, auralink) {
		t.Fatalf("defaults: %q", firstTexts(tt))
	}
	if !slices.Contains(tt.AccessLabels(), "Shortcut set") {
		t.Errorf("no control named Shortcut set: %q", tt.AccessLabels())
	}
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Rewrite.Hotkeys = []settings.Hotkey{{Keys: "F7", Trigger: settings.TriggerTap}}
	})
	if settings.PresetOf(a.settings.Get().Features) != "" {
		t.Fatal("one changed shortcut: preset should be custom")
	}
	clickControl(t, tt, "Shortcut set")
	if !hasExact(tt, "Custom") {
		t.Errorf("Custom when one shortcut is yours: %q", tt.Texts())
	}
	tt.Key(0, ui.KeyHome)
	tt.Key(0, ui.KeyDown)
	tt.Key(0, ui.KeyEnter)
	frames(tt)
	// The second preset: fn's on macOS, Command's on Windows, which
	// never reports fn.
	second := settings.PresetsOn(runtime.GOOS)[1]
	want := map[string][2]string{settings.PresetFn: {"Fn", "Fn+Shift"}, settings.PresetCommand: {"RightCommand", "RightCommand+Shift"}}[second]
	f := a.settings.Get().Features
	if f.Transcribe.Hotkeys[0].Keys != want[0] || f.Translate.Hotkeys[0].Keys != want[1] ||
		f.PasteLast.Keys != "Control+Command+V" || f.Rewrite.Hotkeys[0].Keys != "F7" {
		t.Fatalf("%s: %+v", second, f)
	}
	if settings.PresetOf(f) != "" {
		t.Fatalf("%s with your rewrite: preset %q", second, settings.PresetOf(f))
	}
	if !hasExact(tt, "Custom") {
		t.Errorf("still custom after fn on other slots: %q", tt.Texts())
	}
	// Every shortcut the user's: Custom, and a preset changes none.
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Transcribe.Hotkeys, s.Features.Translate.Hotkeys = nil, nil
		s.Features.PasteLast = settings.Hotkey{Keys: "F6", Trigger: settings.TriggerTap}
	})
	if !hasExact(tt, "Custom") || has(tt, auralink) {
		t.Fatalf("custom: %q", firstTexts(tt))
	}
	clickControl(t, tt, "Shortcut set")
	if n := countText(tt, "Custom"); n != 2 { // the select's and its item's
		t.Errorf("Custom shows %d times with the list open: %q", n, tt.Texts())
	}
	tt.Key(0, ui.KeyHome)
	tt.Key(0, ui.KeyEnter)
	frames(tt)
	if !has(tt, "You changed every shortcut yourself, so the preset leaves them as they are.") || a.settings.Get().Features.PasteLast.Keys != "F6" {
		t.Errorf("nothing to change: %q, %+v", tt.Texts(), a.settings.Get().Features.PasteLast)
	}
}

// countText is how many texts on screen are s.
func countText(tt *ui.Tester, s string) int {
	n := 0
	for _, x := range tt.Texts() {
		if x == s {
			n++
		}
	}
	return n
}

func TestOtherLanguages(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/languages")
	clickControl(t, tt, "You also speak")
	click(t, tt, "Add a language")
	if err := tt.ChooseMenuItem(uitext.LangLabel("ja")); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if err := tt.Click("Add a language"); err != nil {
		t.Fatal(err)
	}
	if slices.Contains(tt.Menu(), uitext.LangLabel("en")) || slices.Contains(tt.Menu(), uitext.LangLabel("ja")) {
		t.Errorf("the menu offers the main language or a chosen one: %q", tt.Menu())
	}
	if err := tt.ChooseMenuItem(uitext.LangLabel("zh")); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if got := a.settings.Get().General.OtherLanguages; !slices.Equal(got, []string{"ja", "zh"}) {
		t.Fatalf("added: %q", got)
	}
	click(t, tt, "Remove "+uitext.LangLabel("ja"))
	if got := a.settings.Get().General.OtherLanguages; !slices.Equal(got, []string{"zh"}) {
		t.Fatalf("removed: %q", got)
	}
	// Choosing it as the main language takes it off the others.
	a.setMainLanguage("zh") // the select's choice
	if got := a.settings.Get().General.MainLanguage; got != "zh" {
		t.Fatalf("main language %q", got)
	}
	if got := a.settings.Get().General.OtherLanguages; len(got) != 0 {
		t.Errorf("main language still among the others: %q", got)
	}
	if got := withoutLanguage([]string{"zh-Hans", "en", "x-unknown"}, "zh"); !slices.Equal(got, []string{"en", "x-unknown"}) {
		t.Errorf("withoutLanguage: %q", got)
	}
	if got := withoutLanguage([]string{"x-unknown", "en"}, "y-unknown"); !slices.Equal(got, []string{"x-unknown", "en"}) {
		t.Errorf("withoutLanguage of an unknown code: %q", got)
	}
}

// TestHideNotesAndMeetings: with Notes and Meetings hidden, their pages leave the sidebar and Notes' shortcut leaves the
// Shortcuts page (#4224).
func TestHideNotesAndMeetings(t *testing.T) {
	translator := i18n.NewTranslator("en")
	prefs := settings.Defaults()
	prefs.Features.Hidden = []string{settings.HideNotes, settings.HideMeetings}
	for _, group := range buildNavViewState(translator, navViewStateInput{Current: "/home", Features: prefs.Features}).Groups {
		for _, page := range group.Pages {
			if page.Path == "/notes" || page.Path == "/meetings" {
				t.Errorf("hidden page %s is in the sidebar", page.Path)
			}
		}
	}
	for _, row := range buildSettingsShortcutsViewState(translator, settingsShortcutsStateInput{Features: prefs.Features}).Rows {
		if row.Feature == hotkey.Note {
			t.Errorf("hidden Notes keeps its shortcut row %+v", row)
		}
	}
}

// TestChineseScriptSetting: Languages says which script Chinese is
// written in and lets the user pick one; the main language's tag holds it,
// and the menu above still reads Chinese.
func TestChineseScriptSetting(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 1200)
	reads := []string{"zh-Hant-TW"}
	old := systemLanguages.Swap(&reads)
	t.Cleanup(func() { systemLanguages.Store(old) })
	a.updateSettings(func(s *settings.Settings) { s.General.MainLanguage = "en" })
	a.navigate("/settings/languages")
	if has(tt, "Write Chinese in") {
		t.Fatal("the script shows for English")
	}
	for _, main := range []string{"zh", "yue"} {
		a.setMainLanguage(main)
		if got := session.SpeechScript(a.prefs, i18n.Locale(), reads); got != "zh-Hant" {
			t.Fatalf("%s, automatic: %q", main, got)
		}
		for _, c := range []struct{ option, tag, script string }{
			{"简体", main + "-Hans", "zh-Hans"}, {"繁體", main + "-Hant", "zh-Hant"},
		} {
			click(t, tt, c.option)
			if got := a.settings.Get().General.MainLanguage; got != c.tag {
				t.Errorf("%s saves %q, want %q", c.option, got, c.tag)
			}
			if got := session.SpeechScript(a.prefs, i18n.Locale(), reads); got != c.script {
				t.Errorf("%s: dictation writes %q, want %q", c.tag, got, c.script)
			}
			if !hasExact(tt, uitext.LangLabel(main)) {
				t.Errorf("%s: the main language's menu: %q", c.tag, tt.Texts())
			}
		}
	}
}

// TestHideFeatures: hiding Notes (features.hidden in the settings file) takes
// its page out of the sidebar and ⌘K and its shortcut out of the event tap;
// without it everything is back. Voxt 1.x could hide unused features; Voxt 2
// always showed them (#3644).
func TestHideFeatures(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400)
	state := func() (sidebar, palette, keys bool) {
		a.navigate("/history")
		frames(tt)
		sidebar = hasExact(tt, "Notes")
		for _, cmd := range a.paletteItems() {
			palette = palette || cmd.id == "go/notes"
		}
		for _, b := range a.hotkeyPlan().Bindings {
			keys = keys || strings.HasPrefix(b.ID, hotkey.Note)
		}
		return
	}
	hide := func(ids ...string) { a.updateSettings(func(s *settings.Settings) { s.Features.Hidden = ids }) }
	if sidebar, palette, keys := state(); !sidebar || !palette || !keys {
		t.Fatalf("shown: sidebar %v, palette %v, shortcut %v", sidebar, palette, keys)
	}
	hide(settings.HideNotes)
	if sidebar, palette, keys := state(); sidebar || palette || keys {
		t.Fatalf("hidden: sidebar %v, palette %v, shortcut %v", sidebar, palette, keys)
	}
	hide()
	if sidebar, palette, keys := state(); !sidebar || !palette || !keys {
		t.Fatalf("shown again: sidebar %v, palette %v, shortcut %v", sidebar, palette, keys)
	}
}

func TestShortcutsOmitSessions(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/shortcuts")
	if has(tt, "Sessions (experimental)") {
		t.Fatalf("Shortcuts still shows the Sessions switch: %q", firstTexts(tt))
	}
}

// TestExperimentalSessionsSettings: Settings → Experiments has the session
// switch (#4005), off by default; Next session's keys are in the settings
// file only.
func TestExperimentalSessionsSettings(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/experiments")
	frames(tt)
	if !has(tt, i18n.Platform("Keep each card’s conversation in the menu bar and Dock", "Keep each card’s conversation in the tray and taskbar")) {
		t.Errorf("no feature description: %q", firstTexts(tt))
	}
	if a.settings.Get().Features.SessionsOn {
		t.Fatal("sessions are on by default")
	}
	if err := tt.ClickControl("Sessions"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if !a.settings.Get().Features.SessionsOn {
		t.Fatal("the switch did not turn sessions on")
	}
	if has(tt, "Next session") || has(tt, "Switched sessions") {
		t.Errorf("rows under the switch: %q", firstTexts(tt))
	}
}

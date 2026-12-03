package main

// Tests of the settings sections: Overlay style, Shortcuts, Experimental, General's
// other languages, and the dialog's size (Audio: settings_audio_test.go;
// the sidebar's automatic rail: shell_nav_test.go; the menu bar:
// tray_test.go).

import (
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

func TestSettingsSectionNavigation(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/general")
	if err := tt.ClickControl("Audio"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if a.shownPath() != "/settings/audio" || !has(tt, "Microphones") {
		t.Fatalf("section: path %q, texts %q", a.shownPath(), firstTexts(tt))
	}
}

func TestOverlayStyleSettings(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/overlay")
	if !has(tt, "Preview") {
		t.Fatalf("section: %q", firstTexts(tt))
	}
	if _, ok := tt.Find("Preview of the overlay"); !ok {
		t.Error("no preview")
	}
	click(t, tt, "Top centre")
	if o := a.settings.Get().Overlay; o.Position != "top" || o.Opacity != settings.DefaultOpacity || o.Margin != 96 || o.ShowTime {
		t.Fatalf("top: %+v", o)
	}
	// A slider's change goes to the overlay and the settings.
	a.settingsForm.ovStyle.opacity = 0.73
	a.overlayEdited()
	if o := a.settings.Get().Overlay; o.Opacity != 0.73 || o.Position != "top" {
		t.Fatalf("opacity: %+v", o)
	}
	// The pill has no buttons; the time shows when it is chosen.
	if _, ok := tt.Find("Stop"); ok {
		t.Error("the preview has a Stop button")
	}
	if has(tt, "0:07") {
		t.Error("the time shows by default")
	}
	if _, ok := tt.Find("Show recording time"); !ok {
		t.Error("no time switch")
	}
	a.settingsForm.ovStyle.showTime = true
	a.overlayEdited()
	if o := a.settings.Get().Overlay; !o.ShowTime || !has(tt, "0:07") {
		t.Errorf("show time: %+v", o)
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
	// A conflict shows on both rows.
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Translate.Hotkeys = []settings.Hotkey{{Keys: "RightOption", Trigger: settings.TriggerTap}}
	})
	if !has(tt, "Transcribe has the same keys and trigger, so only one of them works.") || !has(tt, "Translate has the same keys and trigger, so only one of them works.") {
		t.Errorf("conflict: %q", tt.Texts())
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.Rewrite.Hotkeys = nil })
	if !has(tt, "None") {
		t.Error("a feature without shortcut")
	}
	// The Strict shortcuts row above the table pushes this row near the
	// bottom; with taller fonts (Linux CI) it is below the window.
	scrollToText(tt, "Paste the last result ⌃⌥V")
	click(t, tt, "Paste the last result ⌃⌥V")
	if a.settingsOpen || a.shownPath() != "/transcribe" {
		t.Fatalf("row click: %v %s", a.settingsOpen, a.shownPath())
	}
	a.navigate("/settings/shortcuts")
	click(t, tt, "Translate Right ⌥")
	if a.shownPath() != "/translate" {
		t.Fatalf("Translate row: %s", a.shownPath())
	}
}

func TestShortcutsUseTheTranscribeIcon(t *testing.T) {
	if got := shortcutIcon("transcribe"); got.Name != transcribeIcon.Name {
		t.Fatalf("Transcribe shortcut icon = %q, want %q", got.Name, transcribeIcon.Name)
	}
}

// TestReturnFinishesSetting: Settings → Shortcuts has the switch for
// Return finishing a recording, under the shortcuts, on by default, in
// English and Chinese, and it saves. It was Transcribe's page's, for
// Transcribe alone; it now covers every feature (TestReturnFinishPlanScope).
func TestReturnFinishesSetting(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/shortcuts")
	const title = "Return finishes a recording"
	scrollToText(tt, title)
	if !has(tt, title) || !a.settings.Get().Features.ReturnFinishes {
		t.Fatalf("section: %v %q", a.settings.Get().Features.ReturnFinishes, firstTexts(tt))
	}
	if err := tt.ClickControl(title); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if a.settings.Get().Features.ReturnFinishes {
		t.Fatal("the switch did not turn Return finishing off")
	}
	a.updateSettings(func(s *settings.Settings) { s.General.Language = "zh-Hans" })
	frames(tt)
	scrollToText(tt, "按回车结束录音")
	if !has(tt, "按回车结束录音") {
		t.Errorf("zh-Hans: %q", firstTexts(tt))
	}
}

// TestStrictShortcutsSetting: Settings → Shortcuts has the Strict
// shortcuts switch, off by default, with its line in English and Chinese;
// it shows without scrolling at the default and the smallest window size
// (#3916); it saves, and settings search finds it (#3823).
func TestStrictShortcutsSetting(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/shortcuts")
	const about = "While recording, only the shortcut that started it stops it. Off: any feature's shortcut stops."
	if !has(tt, "Strict shortcuts") || !has(tt, about) || a.settings.Get().Features.StrictShortcuts {
		t.Fatalf("section: %q", firstTexts(tt))
	}
	inView := func(what, title string) {
		t.Helper()
		for _, size := range [][2]int{{windowWidth, windowHeight}, {windowMinWidth, windowMinHeight}} {
			tt.SetSize(size[0], size[1])
			frames(tt)
			if r, ok := tt.Find(title); !ok || r.Y+r.H > float32(size[1]) {
				t.Errorf("%s, %dx%d: Strict shortcuts needs a scroll: %v %v", what, size[0], size[1], r, ok)
			}
		}
		tt.SetSize(windowWidth, windowHeight)
	}
	inView("English", "Strict shortcuts")
	if err := tt.ClickControl("Strict shortcuts"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if !a.settings.Get().Features.StrictShortcuts {
		t.Fatal("the switch did not turn it on")
	}
	a.settingsForm.search = "strict"
	frames(tt)
	if !has(tt, "Strict shortcuts") || hasExact(tt, "Preset") {
		t.Errorf("search: %q", firstTexts(tt))
	}
	a.settingsForm.search = ""
	a.updateSettings(func(s *settings.Settings) { s.General.Language = "zh-Hans" })
	frames(tt)
	if !has(tt, "快捷键严格模式") || !has(tt, "录音时，只有开始录音的那个快捷键能停止它。关闭时，任何功能的快捷键都能停止录音。") {
		t.Errorf("zh-Hans: %q", firstTexts(tt))
	}
	inView("zh-Hans", "快捷键严格模式")
	a.applyShortcutPreset(settings.PresetFn) // its warnings go under the preset, above the switch
	if !has(tt, "Auralink 也用 fn，它运行时，两个 App 都会响应这些键。") {
		t.Errorf("fn preset's warning: %q", firstTexts(tt))
	}
	inView("zh-Hans, fn preset", "快捷键严格模式")
}

// TestShortcutPreset: a preset gives its keys to the shortcuts the user
// did not change, fn's comes with Auralink's and macOS's warnings, and a
// preset with nothing left to change says so.
func TestShortcutPreset(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/shortcuts")
	const auralink = "Auralink uses fn too, so while it runs, both apps react to these keys."
	const globe = "macOS may react to fn too (the Globe key). If it gets in the way, set it to Do Nothing in System Settings → Keyboard."
	if !hasExact(tt, "Right ⌥ (default)") || has(tt, auralink) {
		t.Fatalf("defaults: %q", firstTexts(tt))
	}
	if !slices.Contains(tt.AccessLabels(), "Shortcut preset") {
		t.Errorf("no control named Shortcut preset: %q", tt.AccessLabels())
	}
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Rewrite.Hotkeys = []settings.Hotkey{{Keys: "RightCommand", Trigger: settings.TriggerTap}}
	})
	if settings.PresetOf(a.settings.Get().Features) != "" {
		t.Fatal("one changed shortcut: preset should be custom")
	}
	click(t, tt, "Shortcut preset")
	if !hasExact(tt, "Custom") {
		t.Errorf("Custom when one shortcut is yours: %q", tt.Texts())
	}
	click(t, tt, "fn (Auralink's keys)")
	f := a.settings.Get().Features
	if f.Transcribe.Hotkeys[0].Keys != "Fn" || f.Translate.Hotkeys[0].Keys != "Fn+Shift" ||
		f.PasteLast.Keys != "Control+Command+V" || f.Rewrite.Hotkeys[0].Keys != "RightCommand" {
		t.Fatalf("fn: %+v", f)
	}
	if settings.PresetOf(f) != "" {
		t.Fatalf("fn with your rewrite: preset %q", settings.PresetOf(f))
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
	click(t, tt, "Shortcut preset")
	if n := countText(tt, "Custom"); n != 2 { // the select's and its item's
		t.Errorf("Custom shows %d times with the list open: %q", n, tt.Texts())
	}
	click(t, tt, "Right ⌥ (default)")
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
	a.navigate("/settings/general")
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

// TestSettingsDialogSize: about 720×460 in the default window, a margin
// around it in the smallest, settingsMaxW × settingsMaxH in a large one.
func TestSettingsDialogSize(t *testing.T) {
	th := ui.LightTheme()
	for _, c := range []struct{ w, h, dw, dh float32 }{
		{windowWidth, windowHeight, 720, 457.6},
		{windowMinWidth, windowMinHeight, 612, 387.2},
		{1600, 1000, settingsMaxW, settingsMaxH},
	} {
		dw, dh := settingsDialogSize(th, c.w, c.h)
		if math.Abs(float64(dw-c.dw)) > 0.5 || math.Abs(float64(dh-c.dh)) > 0.5 {
			t.Errorf("%v×%v: %v×%v, want %v×%v", c.w, c.h, dw, dh, c.dw, c.dh)
		}
	}
}

// TestHideNotesAndMeetings: Settings → General lists Notes and Meetings;
// hidden, their pages leave the sidebar and Notes' shortcut leaves the
// Shortcuts page (#4224).
func TestHideNotesAndMeetings(t *testing.T) {
	translator := i18n.NewTranslator("en")
	prefs := settings.Defaults()
	prefs.Features.Hidden = []string{settings.HideNotes, settings.HideMeetings}
	shownByID := map[string]bool{}
	for _, feature := range buildSettingsGeneralViewState(translator, prefs).Features {
		shownByID[feature.ID] = feature.Shown
	}
	for _, featureID := range []string{settings.HideNotes, settings.HideMeetings} {
		if shown, listed := shownByID[featureID]; !listed || shown {
			t.Errorf("General: %s listed %v, shown %v; want listed and unchecked", featureID, listed, shown)
		}
	}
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

// TestHideFeatures: unchecking Translate in Settings → General takes its
// page out of the sidebar and ⌘K and its shortcuts out of the event tap;
// a hidden App enhancement's scene rules are off; checking them brings
// everything back. Voxt 1.x could hide unused features; Voxt 2
// always showed them (#3644).
func TestHideFeatures(t *testing.T) {
	if settings.HideTranslate != hotkey.Translate || settings.HideRewrite != hotkey.Rewrite {
		t.Fatal("Features.Hidden's ids are not internal/hotkey's")
	}
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400)
	state := func() (sidebar, palette, keys, scenes bool) {
		a.navigate("/home")
		frames(tt)
		sidebar = hasExact(tt, "Translate")
		defer func() {
			a.navigate("/settings/general")
			frames(tt)
			if r, ok := tt.Find("Shown features"); ok { // the section's foot, in view
				tt.Scroll(windowWidth/2, 1200, 0, r.Y-600)
				frames(tt)
			}
		}()
		for _, cmd := range a.paletteItems() {
			palette = palette || cmd.id == "go/translate"
		}
		for _, b := range a.hotkeyPlan().Bindings {
			keys = keys || strings.HasPrefix(b.ID, hotkey.Translate+"/")
		}
		_, scenes = a.sceneConfig().Rules()
		return
	}
	if sidebar, palette, keys, scenes := state(); !sidebar || !palette || !keys || !scenes {
		t.Fatalf("shown: sidebar %v, palette %v, shortcuts %v, scenes %v", sidebar, palette, keys, scenes)
	}
	if err := tt.ClickControl("Show Translate"); err != nil {
		t.Fatal(err)
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.Hidden = append(s.Features.Hidden, settings.HideAppEnhancement) })
	if h := a.settings.Get().Features.Hidden; !slices.Equal(h, []string{settings.HideTranslate, settings.HideAppEnhancement}) {
		t.Fatalf("hidden %v", h)
	}
	if sidebar, palette, keys, scenes := state(); sidebar || palette || keys || scenes {
		t.Fatalf("hidden: sidebar %v, palette %v, shortcuts %v, scenes %v", sidebar, palette, keys, scenes)
	}
	if err := tt.ClickControl("Show Translate"); err != nil {
		t.Fatal(err)
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.Hidden = nil })
	if sidebar, palette, keys, scenes := state(); !sidebar || !palette || !keys || !scenes || len(a.settings.Get().Features.Hidden) != 0 {
		t.Fatalf("shown again: sidebar %v, palette %v, shortcuts %v, scenes %v", sidebar, palette, keys, scenes)
	}
}

// TestOverlayPreviewKeepsItsSide: the preview's pill stays in the half of
// the card of the position chosen, closer to the middle the farther the
// distance from the edge, up to the largest (#3785: at 240 the top's pill
// drew at the bottom).
func TestOverlayPreviewKeepsItsSide(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 1600) // the preview on screen
	a.navigate("/settings/overlay")
	for _, pos := range []string{"top", "bottom"} {
		var from [2]float32 // the pill's middle from its edge, at margin 0 and the largest
		for i, margin := range []float64{0, ovMaxMargin} {
			a.updateSettings(func(s *settings.Settings) { s.Overlay.Position, s.Overlay.Margin = pos, margin })
			tt.Frame()
			card, ok := tt.Find("Preview of the overlay")
			pill, ok2 := tt.Find("Input level") // the waveform, centred in the pill
			if !ok || !ok2 {
				t.Fatalf("%s %v: no preview: %q", pos, margin, firstTexts(tt))
			}
			mid := pill.Y + pill.H/2 - card.Y
			if pos == "bottom" {
				mid = card.H - mid
			}
			if mid >= card.H/2 {
				t.Errorf("%s at %v: the pill's middle is %.1f from its edge of a %.1f card: not in its half", pos, margin, mid, card.H)
			}
			from[i] = mid
		}
		if from[1] <= from[0] {
			t.Errorf("%s: the pill is %.1f from its edge at the largest distance, %.1f at none", pos, from[1], from[0])
		}
	}
}

func TestShortcutsOmitSessions(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/shortcuts")
	if has(tt, "Sessions (experimental)") {
		t.Fatalf("Shortcuts still shows the Sessions switch: %q", firstTexts(tt))
	}
}

// TestExperimentalSessionsSettings: Settings → Experimental lists the
// session switch and four shortcut rows (#4005), in English and Chinese;
// Change… opens the recorder, whose pressed keys save.
func TestExperimentalSessionsSettings(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/experimental")
	const description = "Each session keeps its own card and conversation. The session row on the card, the Rewrite card included, switches sessions, adds one with +, deletes the current one with × and renames one on a double-click; the menu bar lists them too. Privacy's history keeps sessions and their titles after a restart."
	if !has(tt, description) {
		t.Errorf("no feature description: %q", firstTexts(tt))
	}
	scrollToText(tt, "Sessions (experimental)")
	if has(tt, "Go to session 1") || a.settings.Get().Features.SessionsOn {
		t.Fatalf("sessions are off by default: %q", firstTexts(tt))
	}
	if err := tt.ClickControl("Sessions (experimental)"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if !a.settings.Get().Features.SessionsOn {
		t.Fatal("the switch did not turn sessions on")
	}
	// Only Next session: the card's row and the menu bar go to a given
	// session, and its number shifts as sessions come and go. No use counts.
	scrollToText(tt, "Next session")
	if !has(tt, "Next session") || !has(tt, "⌥Tab") || has(tt, "Go to session 1") || has(tt, "Switched sessions") {
		t.Errorf("the session rows: %q", firstTexts(tt))
	}
	click(t, tt, "Change…")
	tt.Key(ui.Ctrl|ui.Alt, ui.Key4)
	frames(tt)
	if got := a.settings.Get().Features.Sessions[3].Keys; got != "Control+Option+4" {
		t.Fatalf("the recorder saved %q", got)
	}
	if !hasExact(tt, "⌃⌥4") {
		t.Errorf("the row shows the new keys: %q", firstTexts(tt))
	}
	a.updateSettings(func(s *settings.Settings) { s.General.Language = "zh-Hans" })
	frames(tt)
	if !has(tt, "下一个会话") {
		t.Errorf("zh-Hans: %q", firstTexts(tt))
	}
}

// TestExperimentalEchoSettings: Settings → Experimental has the meeting
// echo cancellation switch, off by default, and under it, only while it is
// on, the switch that keeps the raw microphone, with a notice while
// recordings are not kept; in Chinese too.
func TestExperimentalEchoSettings(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/experimental")
	scrollToText(tt, "Meeting echo cancellation (experimental)")
	if m := a.settings.Get().Features.Meeting; m.EchoCancel || m.EchoRaw {
		t.Fatalf("echo cancellation is off by default: %+v", m)
	}
	if has(tt, "Also keep raw microphone audio") {
		t.Fatalf("the raw switch shows with cancellation off: %q", firstTexts(tt))
	}
	if err := tt.ClickControl("Meeting echo cancellation (experimental)"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if !a.settings.Get().Features.Meeting.EchoCancel {
		t.Fatal("the switch did not turn echo cancellation on")
	}
	scrollToText(tt, "Also keep raw microphone audio")
	if err := tt.ClickControl("Also keep raw microphone audio"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if m := a.settings.Get().Features.Meeting; !m.EchoCancel || !m.EchoRaw {
		t.Fatalf("the raw switch: %+v", m)
	}
	// Recordings are not kept by default, and mic.raw.wav goes with them.
	const unsaved = "Recordings are not saved, so mic.raw.wav is deleted with the meeting's audio when it ends. Turn on Save each recording in Privacy to keep it."
	scrollToText(tt, unsaved)
	if !has(tt, unsaved) {
		t.Errorf("no notice that mic.raw.wav is not kept: %q", firstTexts(tt))
	}
	a.updateSettings(func(s *settings.Settings) { s.Privacy.KeepHistory, s.Privacy.KeepAudio = true, true })
	frames(tt)
	if has(tt, unsaved) {
		t.Errorf("the notice shows with recordings kept: %q", firstTexts(tt))
	}
	a.updateSettings(func(s *settings.Settings) { s.General.Language = "zh-Hans" })
	frames(tt)
	if !has(tt, "同时保留原始麦克风") {
		t.Errorf("zh-Hans: %q", firstTexts(tt))
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.Meeting.EchoCancel = false })
	frames(tt)
	if has(tt, "同时保留原始麦克风") {
		t.Errorf("the raw switch shows with cancellation off: %q", firstTexts(tt))
	}
}

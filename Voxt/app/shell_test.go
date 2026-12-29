package main

import (
	"archive/zip"
	"context"
	"encoding/json"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/lang"
	"github.com/sgl-project/sglang-omni/Voxt/internal/permission"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

func TestBackgroundToastDoesNotRearm(t *testing.T) {
	for _, tc := range []struct {
		name string
		life time.Duration
		add  func(c *ui.Context)
	}{
		{name: "plain", life: 4 * time.Second, add: func(c *ui.Context) { c.Toast("Copied") }},
		{name: "action", life: 8 * time.Second, add: func(c *ui.Context) {
			c.ToastAction("Deleted", "Undo", func() {})
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			local := &shellLocalUI{nav: &navLocalUI{sideW: sidebarWidth}}
			state := &shellViewState{}
			frames, added := 0, false
			tt := ui.NewTester(func(c *ui.Context) {
				frames++
				if !added {
					tc.add(c)
					added = true
				}
				toastsView(c, state, local)
			}, windowWidth, windowHeight)

			tt.SetFocused(false)
			before := frames
			tt.Advance(30 * time.Second)
			if frames != before {
				t.Fatalf("a background toast armed another frame: %d frames in 30 seconds", frames-before)
			}
			if !tt.HasText("Copied") && !tt.HasText("Deleted") {
				t.Fatal("the background toast expired while its timer was paused")
			}

			tt.SetFocused(true)
			tt.Advance(tc.life + 500*time.Millisecond)
			if tt.HasText("Copied") || tt.HasText("Deleted") {
				t.Fatal("the toast did not expire after the window regained focus")
			}
		})
	}
}

func TestAnnouncementModelChangesWithTimeZone(t *testing.T) {
	a, _, _ := newTestApp(t)
	instant := time.Date(2026, time.January, 2, 15, 4, 0, 0, time.UTC)
	a.announceShown = core.Notification{ID: "zone", Time: instant.Add(-time.Hour)}
	a.announceShownOpen = true
	firstAnnouncement := a.announcementModel(instant)
	secondAnnouncement := a.announcementModel(instant.In(time.FixedZone("UTC+8", 8*60*60)))
	if firstAnnouncement == nil || secondAnnouncement == nil || firstAnnouncement.Sub == secondAnnouncement.Sub {
		t.Fatalf("announcement cache kept stale timezone %q and %q", firstAnnouncement.Sub, secondAnnouncement.Sub)
	}
}

func TestSidebarAndShortcuts(t *testing.T) {
	a, _, tt := newTestApp(t)
	if got := a.router.Path(); got != "/home" {
		t.Fatalf("starts at %s", got)
	}
	shipSGLive(t)
	a.updateSettings(func(s *settings.Settings) { s.Features.TasksOn, s.Features.SGLive.On = true, true })
	// Every page of the sidebar shows (no card under the list: 520 tall,
	// the list then scrolls).
	frames(tt)
	a.clearNotices()
	for _, p := range pages {
		// The last rows can sit under the fade at the list's foot: scroll
		// the list to them, as a person would.
		if r, ok := tt.Find(pageTitle(p.path)); ok && r.H < 10 {
			home, _ := tt.Find(pageTitle("/home"))
			tt.Scroll(home.X+home.W/2, float32(windowHeight)/2, 0, 200)
			frames(tt)
		}
		switch {
		case p.path == "/logs": // a link's
			a.openURL(testLinkPrefix + "logs")
		default:
			click(t, tt, pageTitle(p.path))
		}
		if a.router.Path() != p.path {
			t.Fatalf("clicking %s went to %s", p.title, a.router.Path())
		}
	}
	// ⌘1…⌘5.
	for i, path := range shortcutPages {
		tt.Key(ui.Cmd, ui.Key1+ui.Key(i))
		frames(tt)
		if a.router.Path() != path {
			t.Errorf("⌘%d went to %s, want %s", i+1, a.router.Path(), path)
		}
	}
	if len(shortcutPages) != 5 {
		t.Errorf("%d shortcut pages", len(shortcutPages))
	}
	// Settings' directory is an ordinary page, and Settings is its selected
	// sidebar item rather than a dialog over the previous page.
	tt.Key(ui.Cmd, ui.KeyComma)
	frames(tt)
	if a.settingsOpen || a.shownPath() != settingsPath || a.router.Path() != settingsPath || a.nav != settingsPath {
		t.Fatalf("settings: %v %s, chosen %s", a.settingsOpen, a.shownPath(), a.nav)
	}
	// The rail keeps the pages.
	click(t, tt, "Show icons only")
	if !a.prefs.Appearance.Rail {
		t.Fatal("rail not on")
	}
	click(t, tt, "History")
	if a.router.Path() != "/history" {
		t.Errorf("rail: %s", a.router.Path())
	}
	click(t, tt, "Show sidebar")
	if a.prefs.Appearance.Rail {
		t.Error("rail still on")
	}
}

// TestPaletteFitsTheWindow: in the smallest window at the largest
// interface size the ⌘K palette keeps a margin to the window's edges, as
// in a larger one, instead of touching them with its corners cut off.
func TestPaletteFitsTheWindow(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowMinWidth, windowMinHeight)
	a.updateSettings(func(s *settings.Settings) { s.Appearance.Scale = 1.25 })
	a.paletteOpen = true
	frames(tt)
	r, ok := tt.Find(i18n.T("Search commands"))
	if !ok {
		t.Fatal("no palette")
	}
	if red, _, _, _ := tt.Image().At(3, int(r.Y+r.H/2)).RGBA(); red>>8 > 240 {
		t.Errorf("the palette reaches the window's left edge (red %d at x=3 beside its search field)", red>>8)
	}
}

func TestPalettePopulatesItsFirstFrame(t *testing.T) {
	for _, name := range []string{"keyboard", "sidebar"} {
		t.Run(name, func(t *testing.T) {
			a, _, _ := newTestApp(t)
			var counts []int
			var opens []bool
			tt := ui.NewTester(func(c *ui.Context) {
				a.view(c)
				counts = append(counts, len(a.paletteView.Items))
				opens = append(opens, a.paletteOpen)
			}, windowWidth, windowHeight)
			before := len(counts)
			if name == "keyboard" {
				tt.Key(ui.Cmd, ui.KeyK)
			} else if err := tt.Click("Command palette"); err != nil {
				t.Fatal(err)
			}
			for i, open := range opens[before:] {
				if open && counts[before+i] == 0 {
					t.Fatalf("the palette's first open frame has no commands: counts %v, opens %v", counts, opens)
				}
			}
		})
	}
}

func TestPaletteAndDeepLinks(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.Key(ui.Cmd, ui.KeyK)
	frames(tt)
	if !a.paletteOpen {
		t.Fatal("⌘K did not open the palette")
	}
	tt.Type("dictionary")
	frames(tt)
	items := a.paletteItems()
	if len(items) == 0 || items[0].id != "go/dictionary" {
		t.Fatalf("palette items %+v", items)
	}
	tt.Key(0, ui.KeyEnter)
	frames(tt)
	if a.paletteOpen || a.router.Path() != "/dictionary" {
		t.Errorf("palette ran to %s (open %v)", a.router.Path(), a.paletteOpen)
	}
	// Chinese words find commands too, through their translation.
	a.updateSettings(func(s *settings.Settings) { s.General.Language = "zh-Hans" })
	a.paletteQuery = "翻译"
	if items := a.paletteItems(); len(items) == 0 || !slices.ContainsFunc(items, func(c command) bool { return c.id == "go/translate" }) {
		t.Errorf("zh palette %+v", items)
	}
	a.updateSettings(func(s *settings.Settings) { s.General.Language = "en" })

	for link, want := range map[string]string{
		testLinkPrefix + "history":                            "/history",
		testLinkPrefix + "/translate":                         "/translate",
		testLinkPrefix + "settings/audio":                     "/settings/audio",
		"/settings/privacy":                                   "/settings/privacy",
		strings.ToUpper(testLinkPrefix) + "app-enhancement/x": appRulesPath,
	} {
		a.settingsOpen = false
		a.openURL(link)
		if got := a.shownPath(); got != want {
			t.Errorf("%s → %s, want %s", link, got, want)
		}
	}
	a.toasts = nil
	a.openURL(testLinkPrefix + "studio")
	a.openURL("https://example.com/history")
	if len(a.toasts) != 2 || !strings.Contains(a.toasts[0], "Unknown link") {
		t.Errorf("unknown links: %q", a.toasts)
	}
	// The shortcut sheet lists the global shortcuts from the settings.
	tt.Key(ui.Shift, ui.KeySlash)
	if !has(tt, "Right ⌥ ⇧") || !has(tt, "⌃⌥V") || !has(tt, "Paste the last result") {
		t.Errorf("sheet: %q", firstTexts(tt))
	}
}

func TestSettingsPersistAndApply(t *testing.T) {
	dir := t.TempDir()
	a, _, tt := newTestAppIn(t, dir)
	a.navigate("/settings/general")
	frames(tt)
	for _, title := range []string{"Open Voxt at login", "Show Voxt in"} {
		if !has(tt, title) {
			t.Errorf("general lacks %q", title)
		}
	}
	// The language applies at once, menu and all.
	a.settingsForm.language = i18n.Name("zh-Hans")
	a.updateSettings(func(s *settings.Settings) { s.General.Language = "zh-Hans" })
	frames(tt)
	if i18n.Locale() != "zh-Hans" || !has(tt, "设置") {
		t.Errorf("locale %s; texts %q", i18n.Locale(), firstTexts(tt))
	}
	a.updateSettings(func(s *settings.Settings) {
		s.General.MainLanguage = "ja"
		s.Appearance.Theme = "dark"
	})
	a.updateSettings(func(s *settings.Settings) { s.Features.TasksOn = true })
	// Each section shows.
	for _, s := range settingsSections(settings.Features{}) {
		a.navigate("/settings/" + s.id)
		frames(tt)
		wantPath := "/settings/" + s.id
		if to, ok := movedPaths[wantPath]; ok {
			wantPath = to
		}
		if a.shownPath() != wantPath || !has(tt, s.title) {
			t.Errorf("section %s: %s", s.id, a.shownPath())
		}
	}
	// Saved in the library: a new app over it reads them.
	a.quit()
	a.lib.close()
	b, _, _ := newTestAppIn(t, dir)
	if p := b.prefs; p.General.Language != "zh-Hans" || p.General.MainLanguage != "ja" || p.Appearance.Theme != "dark" {
		t.Errorf("reopened: %+v", p)
	}
	if b.settingsForm.mainLanguage != uitext.LangLabel("ja") {
		t.Errorf("form %q", b.settingsForm.mainLanguage)
	}
}

func TestMainLanguagesAreKnown(t *testing.T) {
	for _, code := range mainLanguages {
		if _, ok := lang.Lookup(code); !ok {
			t.Errorf("%s is not in the language table", code)
		}
	}
	if got := uitext.LangLabel("ja"); got != "Japanese (日本語)" {
		t.Errorf("label %q", got)
	}
}

// TestProblemCards: no status bar; what it showed is a card at the foot
// of the sidebar while something is wrong, with the action that fixes
// it, gone once solved; a card dismissed stays away until solved.
func TestProblemCards(t *testing.T) {
	a, fs, tt := newTestApp(t)
	frames(tt)
	if has(tt, "Helper ready") || has(tt, "No provider set up") {
		t.Errorf("a status bar: %q", firstTexts(tt))
	}
	if !hasExact(tt, "No models") || !has(tt, "To start, install a speech model, then set up a language model.") {
		t.Fatalf("no models card: %q", firstTexts(tt))
	}
	cardTitle, _ := tt.Find("No models")
	tt.Move(cardTitle.X+cardTitle.W/2, cardTitle.Y+cardTitle.H/2)
	tt.Advance(time.Second)
	if hasExact(tt, i18n.DateTime(a.notices[0].Time)) {
		t.Fatal("hovering the problem card shows its timestamp over the sidebar navigation")
	}
	click(t, tt, "Open Models")
	if a.shownPath() != modelsPath {
		t.Errorf("its action: %s", a.shownPath())
	}
	tt.Key(0, ui.KeyEscape)
	frames(tt)
	// The helper: a card while it does not run, the newest on top.
	fs.set(helper.Status{State: helper.Failed, Reason: helper.FailMissing, Err: "voxtnew-helper was not found"})
	if !has(tt, "Helper missing") || !has(tt, "2 notifications") || a.notices[0].ID != problemHelper {
		t.Fatalf("missing helper: %q", firstTexts(tt))
	}
	click(t, tt, "Clear all")
	if len(a.notices) != 0 {
		t.Fatalf("cleared: %+v", a.notices)
	}
	a.problemDismissed = nil
	a.checkModels()
	fs.set(helper.Status{State: helper.Failed, Reason: helper.FailMissing, Err: "voxtnew-helper was not found"})
	if !has(tt, "Helper missing") {
		t.Fatalf("missing helper again: %q", firstTexts(tt))
	}
	click(t, tt, "Restart helper")
	if a.helperStatus().State != helper.Ready || has(tt, "Helper missing") {
		t.Errorf("after restart: %+v %q", a.helperStatus(), firstTexts(tt))
	}
	// Dismissed: not again while the problem lasts, even as settings change.
	click(t, tt, "Dismiss")
	if hasExact(tt, "No models") || len(a.notices) != 0 {
		t.Fatalf("dismissed: %+v", a.notices)
	}
	a.updateSettings(func(s *settings.Settings) { s.Appearance.Theme = "dark" })
	if hasExact(tt, "No models") {
		t.Error("came back")
	}
	// Solved, then wrong again: it shows again, with the new text.
	a.local = &fakeLocal{ASRP: &fakeTranscriptions{}}
	a.checkModels() // as installing a model does
	if !hasExact(tt, "No language model") || !has(tt, "Open Models") {
		t.Errorf("language model card: %+v", a.notices)
	}
	// The card follows the language.
	a.updateSettings(func(s *settings.Settings) { s.General.Language = "zh-Hans" })
	frames(tt)
	zh := hasExact(tt, "没有语言模型")
	a.updateSettings(func(s *settings.Settings) { s.General.Language = "en" })
	frames(tt)
	if !zh || !hasExact(tt, "No language model") {
		t.Errorf("the card did not follow the language: zh %v, %q", zh, firstTexts(tt))
	}
	// The rail: a dot on Settings, which opens the cards.
	a.setRail(true)
	frames(tt)
	click(t, tt, "Settings")
	if !a.noticesOpen || !hasExact(tt, "No language model") {
		t.Fatalf("rail popover: %v %q", a.noticesOpen, firstTexts(tt))
	}
	click(t, tt, "Dismiss")
	if len(a.notices) != 0 || a.noticesOpen {
		t.Errorf("dismissed: %+v", a.notices)
	}
	click(t, tt, "Settings")
	if a.shownPath() != settingsPath || !has(tt, "General") {
		t.Error("Settings directory without notifications")
	}
}

func TestPermissionsSettings(t *testing.T) {
	a, fs, tt := newTestApp(t)
	a.navigate("/settings/permissions")
	frames(tt)
	if a.shownPath() != "/settings/permissions" {
		t.Fatalf("shown %s", a.shownPath())
	}
	for _, s := range []string{"Microphone", "Accessibility", "Speech recognition", "Not asked yet"} {
		if !has(tt, s) {
			t.Errorf("section lacks %q", s)
		}
	}
	for _, s := range []string{"Browsers", "Safari"} {
		if has(tt, s) {
			t.Errorf("section still shows %q", s)
		}
	}
	// The helper's view of the permissions wins: the microphone is not
	// asked yet there.
	if !slices.Contains(fs.methods(), proto.MethodPermissionsStatus) || a.perms.mic != permission.NotDetermined || a.perms.access || a.perms.speech != permission.NotDetermined {
		t.Errorf("permissions %+v after %v", a.perms, fs.methods())
	}
	// A recheck keeps what is shown until the helper answers: this
	// process's read (the microphone allowed) never shows in between
	// (#4365).
	fs.handlers[proto.MethodPermissionsStatus] = func(json.RawMessage) (any, error) {
		return proto.PermissionsResult{Microphone: proto.PermDenied, SpeechRecognition: proto.PermNotDetermined}, nil
	}
	var held []func()
	a.postQueue = func(fn func()) { held = append(held, fn) }
	a.recheckPermissions()
	if a.perms.mic != permission.NotDetermined || a.perms.speech != permission.NotDetermined {
		t.Errorf("before the helper answered: %+v", a.perms)
	}
	a.postQueue = nil
	for _, fn := range held {
		fn()
	}
	if len(held) == 0 || a.perms.mic != permission.Denied {
		t.Errorf("after the helper answered (%d posts): %+v", len(held), a.perms)
	}
	// An older helper does not read Speech Recognition: this process does.
	fs.handlers[proto.MethodPermissionsStatus] = func(json.RawMessage) (any, error) {
		return proto.PermissionsResult{Microphone: proto.PermNotDetermined}, nil
	}
	a.permSys.(*permission.Fake).Speech = permission.Granted
	a.recheckPermissions()
	if a.perms.speech != permission.Granted {
		t.Errorf("speech with an older helper: %+v", a.perms)
	}
	if slices.ContainsFunc(fs.methods(), func(m string) bool { return strings.HasPrefix(m, "automation.") }) {
		t.Errorf("asked for Automation: %v", fs.methods())
	}
	// Allow…: the first is the microphone's, through the helper.
	click(t, tt, "Allow…")
	if !slices.Contains(fs.methods(), proto.MethodPermissionsRequest) || a.perms.mic != permission.Granted {
		t.Errorf("microphone after asking: %+v", a.perms)
	}
	if f := a.permSys.(*permission.Fake); f.Prompted != 0 {
		t.Errorf("asked from the app: %d", f.Prompted)
	}
	// Speech Recognition is asked through the helper too, and its answer shows.
	a.askPermission(proto.PermissionSpeechRecognition, nil)
	if a.perms.speech != permission.Granted {
		t.Errorf("speech recognition after asking: %+v", a.perms)
	}
	// Without the helper, Accessibility is asked from the app.
	fs.set(helper.Status{State: helper.Failed, Reason: helper.FailCrashed})
	a.askPermission(proto.PermissionAccessibility, nil)
	if f := a.permSys.(*permission.Fake); f.Prompted != 1 {
		t.Errorf("accessibility prompts: %d", f.Prompted)
	}
}

// TestPermissionsAskRequired: the section groups the permissions Voxt
// needs (the microphone, Accessibility) apart from the optional one
// (Speech Recognition), and one button asks for each needed one not
// allowed yet, in turn: the microphone's prompt, then Accessibility's
// once it was answered; the rows show the answers, and the button goes
// once nothing is left to ask.
func TestPermissionsAskRequired(t *testing.T) {
	a, fs, tt := newTestApp(t)
	a.navigate("/settings/permissions")
	frames(tt)
	if !hasExact(tt, "Needed") || !hasExact(tt, "For some features") {
		t.Fatalf("no groups: %q", tt.Texts())
	}
	click(t, tt, "Ask for the required permissions")
	if !slices.Equal(fs.asked, []string{proto.PermissionMicrophone, proto.PermissionAccessibility}) || a.perms.mic != permission.Granted || !has(tt, "Allowed") {
		t.Fatalf("asked %v, permissions %+v", fs.asked, a.perms)
	}
	a.perms.access = true // allowed in System Settings
	if has(tt, "Ask for the required permissions") {
		t.Error("the button stays with nothing to ask")
	}
}

// TestPermissionsMoved: the old page's path and deep links open the
// settings section; the sidebar has no such page.
func TestPermissionsMoved(t *testing.T) {
	a, _, tt := newTestApp(t)
	if slices.ContainsFunc(pages, func(p navPage) bool { return p.path == "/permissions" }) {
		t.Error("Permissions is still a page of the sidebar")
	}
	for _, open := range []func(){
		func() { a.navigate("/permissions") },
		func() { a.openURL(testLinkPrefix + "permissions") },
		func() { a.openURL(testLinkPrefix + "settings/permissions") },
	} {
		a.settingsOpen = false
		a.navigate("/home")
		open()
		frames(tt)
		if a.shownPath() != "/settings/permissions" {
			t.Errorf("shown %s", a.shownPath())
		}
	}
	if a.router.Path() != "/home" {
		t.Errorf("page under the dialog %s", a.router.Path())
	}
}

// TestModelsMovedToSettings: both model resources have one home in Settings;
// their old pages, deep links and palette commands open the same sections.
func TestModelsMovedToSettings(t *testing.T) {
	a, _, tt := newTestApp(t)
	for _, path := range []string{"/models", "/language-models"} {
		if slices.ContainsFunc(pages, func(p navPage) bool { return p.path == path }) {
			t.Errorf("%s is still a page of the sidebar", path)
		}
	}
	for _, tc := range []struct {
		open func()
		want string
	}{
		{func() { a.navigate("/models") }, "/settings/models"},
		{func() { a.openURL(testLinkPrefix + "models") }, "/settings/models"},
		{func() { a.navigate("/language-models") }, "/settings/language-models"},
		{func() { a.openURL(testLinkPrefix + "language-models") }, "/settings/language-models"},
	} {
		a.settingsOpen = false
		a.navigate("/home")
		tc.open()
		frames(tt)
		if got := a.shownPath(); got != tc.want {
			t.Errorf("shown %s, want %s", got, tc.want)
		}
		if a.router.Path() != "/home" {
			t.Errorf("page under the dialog %s", a.router.Path())
		}
	}
	for _, link := range []string{testLinkPrefix + "models/network", testLinkPrefix + "settings/models/network"} {
		a.openURL(link)
		if a.shownPath() != "/settings/storage" { // Proxy and Download models from
			t.Errorf("%s → %s", link, a.shownPath())
		}
	}
	for id, want := range map[string]string{"go/models": "/settings/models", "go/language-models": "/settings/language-models"} {
		i := slices.IndexFunc(a.commands(), func(cmd command) bool { return cmd.id == id })
		if i < 0 {
			t.Errorf("palette command %s is gone", id)
			continue
		}
		cmd := a.commands()[i]
		a.runCommand(cmd)
		frames(tt)
		if a.shownPath() != want {
			t.Errorf("%s → %s, want %s", id, a.shownPath(), want)
		}
	}
}

// TestPrivacyNamesSpeechServices: a remote speech service gets the
// recordings, so the microphone prompts (the app's in both languages and the
// helper's) say so instead of "the audio never leaves the Mac". They name
// SGLive too, whose microphone stays on.
func TestPrivacyNamesSpeechServices(t *testing.T) {
	for file, prompt := range map[string]struct {
		next    int
		service string
	}{"mygo.json": {0, "speech service"}, "helper/Support/Info.plist": {1, "speech service"}, "resources/darwin/zh-Hans.lproj/InfoPlist.strings": {0, "语音服务"}} {
		b, err := os.ReadFile(file)
		if err != nil {
			t.Fatal(err)
		}
		lines := strings.Split(string(b), "\n")
		i := slices.IndexFunc(lines, func(l string) bool { return strings.Contains(l, "NSMicrophoneUsageDescription") })
		if i += prompt.next; i < prompt.next || i >= len(lines) || !strings.Contains(lines[i], prompt.service) || !strings.Contains(lines[i], "SGLive") {
			t.Errorf("%s: the microphone prompt does not name the speech service and SGLive", file)
		}
	}
}

func TestPrivacyClearsHistory(t *testing.T) {
	a, _, tt := newTestApp(t)
	h := a.lib.store.History()
	for i, id := range []string{"a", "b"} {
		h.Put(context.Background(), store.Entry{ID: id, Kind: store.KindTranscribe, CreatedAt: time.Now().Add(time.Duration(i) * time.Second), Result: "x"})
	}
	tt.SetSize(windowWidth, 1000)
	a.navigate("/settings/storage")
	frames(tt)
	click(t, tt, "Clear history…")
	if !a.clearHistoryAsk {
		t.Fatal("no confirmation")
	}
	click(t, tt, "Delete history")
	if list, _ := h.List(context.Background(), store.HistoryQuery{}); len(list) != 0 {
		t.Errorf("%d entries left", len(list))
	}
	if !slices.ContainsFunc(a.toasts, func(s string) bool { return s == "Deleted 2 entries" }) && !has(tt, "Deleted 2 entries") {
		t.Errorf("toasts %q", a.toasts)
	}
	// Keeping no history turns the recordings off too.
	a.settingsForm.keepAudio = true
	a.updateSettings(func(s *settings.Settings) { s.Privacy.KeepAudio = true })
	clickControl(t, tt, "Keep a history")
	if a.prefs.Privacy.KeepHistory || a.prefs.Privacy.KeepAudio {
		t.Errorf("privacy %+v", a.prefs.Privacy)
	}
}

func TestNotificationsAndLogs(t *testing.T) {
	a, _, tt := newTestApp(t)
	frames(tt)
	a.clearNotices() // the services' card
	a.notify(core.SeverityWarning, "Helper out of date", "Rebuild it", "/settings/about")
	frames(tt)
	if len(a.notices) != 1 || !has(tt, "Helper out of date") || !has(tt, "Rebuild it") {
		t.Fatalf("notices %+v", a.notices)
	}
	click(t, tt, "Open")
	if a.shownPath() != "/settings/about" {
		t.Errorf("notice link: %s", a.shownPath())
	}
	a.settingsOpen = false
	a.logs.Append(core.LogEntry{Time: time.Now(), Level: core.SeverityInfo, Source: helper.LogSource, Message: "fake helper ready"})
	a.logs.Append(core.LogEntry{Time: time.Now(), Level: core.SeverityInfo, Source: "app", Message: "VoxtNew started"})
	a.navigate("/logs")
	a.logsSource = helper.LogSource
	if !has(tt, "fake helper ready") || has(tt, "VoxtNew started") {
		t.Errorf("logs: %q", firstTexts(tt))
	}
	tt.Key(ui.Cmd|ui.Shift, ui.KeyL)
	frames(tt)
	if !a.logsPanel {
		t.Error("⇧⌘L")
	}
}

func TestAboutAndBundle(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/about")
	if !has(tt, "Report a problem") || !has(tt, "Source code") || has(tt, "Website") {
		t.Errorf("about: %q", firstTexts(tt))
	}
	d := a.diagnosticsText()
	if !strings.Contains(d, "Helper: 0.1.0 (ready)") || !strings.Contains(d, "Helper protocol: 1") {
		t.Errorf("diagnostics:\n%s", d)
	}
	a.sys = &sysInfo{GPUs: []gpuInfo{
		{Name: "Intel(R) UHD Graphics 770", Driver: "31.0.101.5592"}, // shares the PC's memory
		{Name: "NVIDIA GeForce RTX 3050", Driver: "32.0.16.1742", Memory: 8 << 30},
	}}
	if d := a.diagnosticsText(); !strings.Contains(d, "GPU: Intel(R) UHD Graphics 770 · driver 31.0.101.5592\nGPU: NVIDIA GeForce RTX 3050 · 8 GB · driver 617.42\n") {
		t.Errorf("the graphics cards in the diagnostics:\n%s", d)
	}
	bundleDir = t.TempDir()
	t.Cleanup(func() { bundleDir = "" })
	a.navigate("/settings/general")
	frames(tt)
	clickControl(t, tt, "Save diagnostics…")
	if ents, _ := os.ReadDir(bundleDir); len(ents) != 1 || !strings.HasSuffix(ents[0].Name(), ".zip") {
		t.Errorf("bundle: %v", ents)
	}
	if u := a.bugReportURL(); !strings.HasPrefix(u, issuesURL+"?") || !strings.Contains(u, "Diagnostics") {
		t.Errorf("bug url %s", u)
	}
}

// TestSaveDiagnosticsNamesTheMachine: Save diagnostics is in Settings →
// General, so what it saves names the machine without a visit to About,
// also when it is clicked before anything was read.
func TestSaveDiagnosticsNamesTheMachine(t *testing.T) {
	read := readSysInfo
	bundleDir = t.TempDir()
	t.Cleanup(func() { readSysInfo, bundleDir = read, "" })
	readSysInfo = func() sysInfo {
		return sysInfo{OS: "Windows 11", GPUs: []gpuInfo{{Name: "NVIDIA GeForce RTX 3050"}}}
	}
	a, _, _ := newTestApp(t)
	var posts []func() // what background work hands back, held until after the click
	a.postQueue = func(fn func()) { posts = append(posts, fn) }
	a.navigate("/settings/general")
	a.saveBundle()
	for len(posts) > 0 {
		fn := posts[0]
		posts = posts[1:]
		fn()
	}
	files, _ := filepath.Glob(filepath.Join(bundleDir, "*.zip"))
	if len(files) != 1 {
		t.Fatalf("bundle: %v", files)
	}
	z, err := zip.OpenReader(files[0])
	if err != nil {
		t.Fatal(err)
	}
	defer z.Close()
	d, err := fs.ReadFile(z, "diagnostics.txt")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(d), "System: Windows 11\n") || !strings.Contains(string(d), "GPU: NVIDIA GeForce RTX 3050\n") {
		t.Errorf("diagnostics:\n%s", d)
	}
}

// TestHelperProcess runs the shell over a real supervisor and the fake
// helper process: the status bar follows the handshake, Settings →
// Permissions asks it, and its hotkey events reach the log.
func TestHelperProcess(t *testing.T) {
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	lib, err := openLibrary(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(lib.close)
	queue := make(chan func(), 256)
	a := newApp(lib, &helperHost{bin: self, env: helpertest.Env("press=transcribe/0")})
	a.postQueue = func(fn func()) { queue <- fn }
	pump := func(what string, cond func() bool) {
		t.Helper()
		deadline := time.After(5 * time.Second)
		for !cond() {
			select {
			case fn := <-queue:
				fn()
			case <-deadline:
				t.Fatalf("timed out waiting for %s", what)
			}
		}
	}
	a.connectHelper()
	a.startHelper()
	t.Cleanup(a.quit)
	pump("the helper", func() bool { return a.helperStatus().State == helper.Ready })
	pump("the permissions", func() bool { return a.perms.checked && a.perms.access })
	// A hotkey.event of no request goes to helperNotified.
	raw, err := a.host.sup.Call(context.Background(), "", proto.MethodHotkeyConfigure, proto.HotkeyConfigureParams{Bindings: []proto.HotkeyBinding{
		{ID: "transcribe/0", Modifiers: map[string]string{proto.ModFn: proto.SideAny}, Behavior: proto.BehaviorTap}}}, nil)
	if err != nil || !strings.Contains(string(raw), `"installed":true`) {
		t.Fatalf("configure: %s %v", raw, err)
	}
	pump("the tap", func() bool {
		return slices.ContainsFunc(a.logs.Tail(50, helper.LogSource), func(e core.LogEntry) bool {
			return e.Message == "hotkey transcribe/0 trigger in com.tinyspeck.slackmacgap"
		})
	})
}

// A page that moved into Settings keeps its section's icon in the
// command palette.
func TestCommandIconsMovedPages(t *testing.T) {
	if ic := commandIcon("go/models"); ic == nil || *ic != modelsIcon {
		t.Error("go/models lost the Speech models icon")
	}
	if ic := commandIcon("go/language-models"); ic == nil || *ic != remoteIcon {
		t.Error("go/language-models lost the Language models icon")
	}
	if ic := commandIcon("go/history"); ic == nil || *ic != historyIcon {
		t.Error("go/history lost the page icon")
	}
}

package main

import (
	"context"
	"encoding/json"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// sampleRules are the groups the tests and snapshots use.
func sampleRules() appctx.Rules {
	return appctx.Rules{Version: appctx.Version, Groups: []appctx.Group{
		{ID: "g-chat", Name: "Team chat", Enabled: true, Prompt: "This is a team chat: short and casual, no greetings or sign-offs.",
			Apps:    []appctx.App{{BundleID: "com.tinyspeck.slackmacgap", Name: "Slack"}, {BundleID: "com.tencent.xinWeChat", Name: "WeChat"}},
			AutoKey: "Return", Features: appctx.Features{Transcribe: true, Rewrite: true}},
		{ID: "g-code", Name: "Code review", Enabled: true, Prompt: "Code review comments: keep identifiers as said, wrap code in backticks.",
			URLs: []string{"github.com", "gitlab.com/acme/*"}, Features: appctx.DefaultFeatures},
		{ID: "g-work", Name: "Work browser", Enabled: false, Prompt: "Formal English for {{APP_NAME}}.",
			Apps: []appctx.App{{BundleID: "com.google.Chrome", Name: "Google Chrome"}}, Features: appctx.Features{Transcribe: true, Translate: true, Rewrite: true}},
	}}
}

// browserURLs makes the fake supervisor answer browser.url and app.list.
func browserURLs(fs *fakeSupervisor, urls map[string]string) {
	fs.mu.Lock()
	defer fs.mu.Unlock()
	fs.handlers[proto.MethodBrowserURL] = func(raw json.RawMessage) (any, error) {
		var p proto.BrowserURLParams
		json.Unmarshal(raw, &p)
		res := proto.BrowserURLResult{BundleID: p.BundleID, Via: proto.URLViaNone, MS: 3}
		if u := urls[p.BundleID]; u != "" {
			res.URL, res.Via = u, proto.URLViaAXDocument
		} else {
			res.Error = "no focused window"
		}
		return res, nil
	}
	fs.handlers[proto.MethodAppList] = func(json.RawMessage) (any, error) {
		var apps []proto.AppInfo
		for _, app := range helpertest.Apps {
			apps = append(apps, proto.AppInfo{BundleID: app.BundleID, Name: app.Name, Running: true, PID: app.PID})
		}
		// By name, as the helper lists them: Apps is a map, and the
		// snapshots must not change with its order.
		slices.SortFunc(apps, func(x, y proto.AppInfo) int { return strings.Compare(x.Name, y.Name) })
		apps = append(apps, helpertest.Installed...)
		return proto.AppListResult{Apps: apps}, nil
	}
}

var chromeApp = proto.App{PID: 901, BundleID: "com.google.Chrome", Name: "Google Chrome"}

// aeTester is the test app on the App enhancement page, in a tall window.
func aeTester(t *testing.T) (*app, *fakeSupervisor, *ui.Tester) {
	t.Helper()
	a, fs, tt := newTestApp(t)
	browserURLs(fs, map[string]string{chromeApp.BundleID: "https://github.com/hehehai/voxtnew/pulls"})
	tt.SetSize(windowWidth, 1600)
	a.navigate(appRulesPath)
	frames(tt)
	return a, fs, tt
}

// storedRules reads the document from the store.
func storedRules(t *testing.T, a *app) appctx.Rules {
	t.Helper()
	data, ok, err := a.lib.store.Documents().Get(context.Background(), appctx.Key)
	if err != nil || !ok {
		t.Fatalf("no document: %v", err)
	}
	r, err := appctx.Parse(data)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func TestAppEnhancementEmpty(t *testing.T) {
	a, _, tt := aeTester(t)
	for _, s := range []string{"App rules", "New rule…", "Write differently in the apps you choose", "No app rules yet"} {
		if !has(tt, s) {
			t.Errorf("no %q in %q", s, firstTexts(tt))
		}
	}
	click(t, tt, "New rule…")
	if !a.aeUI.editing {
		t.Error("the new rule's editor did not open")
	}
	click(t, tt, "Cancel")
	if len(a.aeRules.Groups) != 0 {
		t.Fatalf("Cancel kept a rule: %+v", a.aeRules)
	}
	click(t, tt, "New rule…")
	if !has(tt, "New app rule") {
		t.Fatalf("no sheet: %q", firstTexts(tt))
	}
	click(t, tt, "Add rule")
	if len(a.aeRules.Groups) != 1 || a.aeUI.sel != a.aeRules.Groups[0].ID || !has(tt, "Rule added") {
		t.Fatalf("rules %+v", a.aeRules)
	}
	g := storedRules(t, a).Groups[0]
	if g.Name != "Rule 1" || !g.Enabled || g.Features != appctx.DefaultFeatures {
		t.Errorf("stored %+v", g)
	}
	// The master switch is in the settings file only.
	a.updateSettings(func(s *settings.Settings) { s.AppEnhancement.Enabled = false })
	if !has(tt, "App rules are off") {
		t.Errorf("the page does not say the rules are off: %q", firstTexts(tt))
	}
}

func TestAppEnhancementEdit(t *testing.T) {
	a, _, tt := aeTester(t)
	a.setRules(sampleRules())
	a.aeUI.sel = "g-code"
	frames(tt)
	click(t, tt, "Edit…")
	for _, s := range []string{"Team chat", "Code review", "Work browser", "Slack, WeChat", "Instruction", "Works when you use github.com, gitlab.com/acme/*", "Use this rule", "Added after your instructions"} {
		if !has(tt, s) {
			t.Errorf("no %q", s)
		}
	}
	// Name and prompt: typed, kept, saved.
	click(t, tt, "Rule name")
	tt.Type(" 2")
	frames(tt)
	clickControl(t, tt, "Instruction")
	if !has(tt, "Instruction for Code review 2") {
		t.Fatalf("no text sheet: %q", firstTexts(tt))
	}
	tt.Key(ui.Ctrl, ui.KeyEnd)
	tt.Type(" Thanks.")
	click(t, tt, "Save")
	if g, _ := storedRules(t, a).Group("g-code"); g.Name != "Code review" {
		t.Fatalf("stored before Done: %q", g.Name)
	}
	click(t, tt, "Done")
	click(t, tt, "Edit…")
	g, _ := storedRules(t, a).Group("g-code")
	if g.Name != "Code review 2" || !strings.HasSuffix(g.Prompt, "backticks. Thanks.") {
		t.Errorf("stored %q %q", g.Name, g.Prompt)
	}
	// Features: Translate on.
	clickControl(t, tt, "Use for")
	if err := tt.ChooseMenuItem("Translate"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if g := a.aeDraft.group; !g.Features.Translate || !g.Features.Transcribe {
		t.Errorf("features %+v", g.Features)
	}
	// Website rules: an invalid one says why; a valid one is added.
	click(t, tt, "Add apps and websites")
	click(t, tt, "New website rule")
	tt.Type("not a site")
	click(t, tt, "Add website rule")
	if !has(tt, "A website rule cannot contain spaces.") {
		t.Errorf("no error: %q", firstTexts(tt))
	}
	a.aeUI.urlIn = "*.notion.so"
	frames(tt)
	click(t, tt, "Add website rule")
	if g := a.aeDraft.group; len(g.URLs) != 3 || g.URLs[2] != "*.notion.so" || a.aeUI.urlIn != "" {
		t.Errorf("urls %q", g.URLs)
	}
	a.aeUI.urlIn = "GitHub.com/"
	frames(tt)
	click(t, tt, "Add website rule")
	if !has(tt, "This rule already has it") {
		t.Error("duplicate rule added")
	}
	click(t, tt, "Remove gitlab.com/acme/*")
	if g := a.aeDraft.group; len(g.URLs) != 2 {
		t.Errorf("urls after remove %q", g.URLs)
	}
	// Done here goes back to the sheet, whose Done saves.
	click(t, tt, "Done")
	click(t, tt, "Done")
	if g, _ := storedRules(t, a).Group("g-code"); len(g.URLs) != 2 || !g.Features.Translate {
		t.Fatalf("stored %+v", g)
	}
	// Delete the rule.
	click(t, tt, "More actions")
	if err := tt.ChooseMenuItem("Delete rule…"); err != nil {
		t.Fatal(err)
	}
	click(t, tt, "Delete")
	if _, ok := storedRules(t, a).Group("g-code"); ok {
		t.Error("not deleted")
	}
}

func TestAppEnhancementAutoKey(t *testing.T) {
	a, _, tt := aeTester(t)
	a.setRules(sampleRules())
	a.aeUI.sel = "g-chat"
	frames(tt)
	if !has(tt, "Return") {
		t.Errorf("Return not shown: %q", firstTexts(tt))
	}
	a.aeUI.editing = true
	frames(tt)
	a.aeUI.keyCustom, a.aeUI.keyText = true, "Shift+Fn"
	frames(tt)
	click(t, tt, "Custom key after inserting")
	tt.Key(0, ui.KeyEnter)
	if !has(tt, i18n.Platform("Enter one key, with or without modifiers: Return, Command+Return, Tab.", "Enter one key, with or without modifiers: Enter, Ctrl+Enter, Tab.")) {
		t.Errorf("no error: %q", firstTexts(tt))
	}
	a.aeUI.keyText = "command+return"
	frames(tt)
	click(t, tt, "Custom key after inserting")
	tt.Key(0, ui.KeyEnter)
	click(t, tt, "Done")
	if g, _ := storedRules(t, a).Group("g-chat"); g.AutoKey != "Command+Return" {
		t.Errorf("auto key %q", g.AutoKey)
	}
}

func TestAppEnhancementDraftReset(t *testing.T) {
	a, _, tt := aeTester(t)
	a.setRules(sampleRules())
	a.aeUI.editFor = "g-chat"
	a.aeUI.urlIn = "draft.example.com"
	a.aeUI.keyCustom = true
	a.aeUI.keyText = "Command+Return"
	a.aeUI.sel, a.aeUI.editing = "g-code", true
	frames(tt)
	frames(tt)
	if a.aeUI.urlIn != "" || a.aeUI.keyCustom || a.aeUI.keyText != "" {
		t.Fatalf("drafts followed the selection: %+v", a.aeUI)
	}
	a.aeUI.editing = false
	frames(tt)
	a.aeUI.sel, a.aeUI.editing = "g-chat", true
	frames(tt)
	clickControl(t, tt, "Then press")
	click(t, tt, "Custom…")
	a.aeUI.keyText = "Command+Return"
	frames(tt)
	clickControl(t, tt, "Then press")
	click(t, tt, "Nothing")
	frames(tt)
	clickControl(t, tt, "Then press")
	click(t, tt, "Custom…")
	frames(tt)
	if a.aeUI.keyText != "" {
		t.Fatalf("reopened custom key with %q, want the committed empty key", a.aeUI.keyText)
	}
}

func TestAppEnhancementAppListLateReply(t *testing.T) {
	a, _, _ := aeTester(t)
	a.aeCatalog.seq = 2
	a.aeCatalog.loading = true
	a.finishAppList(2, proto.AppListResult{Apps: []proto.AppInfo{{BundleID: "com.example.new", Name: "New"}}}, nil)
	a.finishAppList(1, proto.AppListResult{Apps: []proto.AppInfo{{BundleID: "com.example.old", Name: "Old"}}}, nil)
	if a.aeCatalog.loading || len(a.aeCatalog.apps) != 1 || a.aeCatalog.apps[0].BundleID != "com.example.new" {
		t.Fatalf("late reply replaced the newer catalog: %+v", a.aeCatalog)
	}
}

func TestAppEnhancementModelCache(t *testing.T) {
	a, _, _ := aeTester(t)
	a.setRules(sampleRules())
	first := a.appEnhancementModel()
	second := a.appEnhancementModel()
	if &first.Groups[0] != &second.Groups[0] {
		t.Fatal("unchanged input rebuilt the view state")
	}
	a.aeUI.sel = "g-code"
	selected := a.appEnhancementModel()
	if selected.Detail.ID != "g-code" || &first.Groups[0] == &selected.Groups[0] {
		t.Fatal("selection did not invalidate the view state")
	}
	previousLocale := i18n.Locale()
	t.Cleanup(func() { i18n.SetLocale(previousLocale) })
	i18n.SetLocale("zh-Hans")
	localized := a.appEnhancementModel()
	if localized.Detail.Features[0].Label != "转录" {
		t.Fatalf("locale did not invalidate the view state: %+v", localized.Detail.Features[0])
	}
	i18n.SetLocale("en")
	a.aeUI.browsersOpen = true
	a.urlReads["com.apple.Safari"] = urlRead{ok: true}
	browsers := a.appEnhancementModel()
	found := false
	for _, browser := range browsers.Browsers.Rows {
		if browser.Ref.BundleID == "com.apple.Safari" && browser.StatusText == "Address read" {
			found = true
		}
	}
	if !found {
		t.Fatal("browser read did not invalidate the view state")
	}
}

func appActivated(app proto.App) proto.Message {
	m, _ := proto.NewNotification(proto.MethodAppActivated, app)
	return m
}

func TestAppEnhancementApps(t *testing.T) {
	a, _, tt := aeTester(t)
	a.setRules(sampleRules())
	a.aeUI.sel = "g-code"
	frames(tt)
	a.aeUI.editing = true
	frames(tt)
	click(t, tt, "Add apps and websites")
	for _, s := range []string{"Apps and websites for Code review", "Slack", "Mail", "Running"} {
		if !has(tt, s) {
			t.Errorf("no %q in %q", s, firstTexts(tt))
		}
	}
	click(t, tt, "Mail") // not Notes: the sidebar has a page of that name
	click(t, tt, "Bundle ID")
	tt.Type("com.example.editor")
	click(t, tt, "Add bundle ID")
	g := a.aeDraft.group
	if !g.HasApp("com.apple.mail") || !g.HasApp("com.example.editor") {
		t.Errorf("apps %+v", g.Apps)
	}
	click(t, tt, "Remove Mail")
	if g := a.aeDraft.group; g.HasApp("com.apple.mail") {
		t.Error("not removed")
	}
}

func TestAppEnhancementBrowsers(t *testing.T) {
	a, _, tt := aeTester(t)
	a.setRules(sampleRules())
	a.urlReads["com.google.Chrome"] = urlRead{ok: true}
	a.urlReads["com.apple.Safari"] = urlRead{err: "no web area"}
	frames(tt)
	click(t, tt, "Browsers")
	for _, s := range []string{"Microsoft Edge", "Brave Browser", "Arc", "Address read", "No address: app only"} {
		if !has(tt, s) {
			t.Errorf("no %q", s)
		}
	}
	a.aeUI.brID, a.aeUI.brName = "org.example.browser", "Example"
	frames(tt)
	click(t, tt, "Add browser")
	if bs := a.lib.settings.Get().AppEnhancement.Browsers; len(bs) != 1 || bs[0].BundleID != "org.example.browser" {
		t.Fatalf("browsers %+v", bs)
	}
	click(t, tt, "Remove Example")
	if bs := a.lib.settings.Get().AppEnhancement.Browsers; len(bs) != 0 {
		t.Errorf("browsers %+v", bs)
	}
}

// TestAppEnhancementBrowsersWithoutGroups: the browsers are a page setting, so they open before any rule exists.
func TestAppEnhancementBrowsersWithoutGroups(t *testing.T) {
	_, _, tt := aeTester(t)
	click(t, tt, "Browsers")
	frames(tt)
	if !has(tt, "Microsoft Edge") {
		t.Fatalf("no browsers dialog in %q", firstTexts(tt))
	}
}

// TestAppEnhancementReload: the groups come back after a restart.
func TestAppEnhancementReload(t *testing.T) {
	dir := t.TempDir()
	a, _, _ := newTestAppIn(t, dir)
	a.setRules(sampleRules())
	a.quit()
	a.lib.close()
	b, _, _ := newTestAppIn(t, dir)
	if len(b.aeRules.Groups) != 3 || len(b.aeBook.get().Groups) != 3 {
		t.Errorf("reloaded %+v", b.aeRules)
	}
}

// TestSceneConfig: the sessions' view of app enhancement, and what the
// address reads tell the page.
func TestSceneConfig(t *testing.T) {
	a, fs, _ := newTestApp(t)
	browserURLs(fs, map[string]string{chromeApp.BundleID: "https://github.com/x"})
	a.setRules(sampleRules())
	sc := a.sceneConfig()
	if r, on := sc.Rules(); !on || len(r.Groups) != 3 {
		t.Errorf("rules %v %d", on, len(r.Groups))
	}
	if !sc.IsBrowser("com.brave.Browser") || sc.IsBrowser("com.tinyspeck.slackmacgap") {
		t.Error("IsBrowser")
	}
	a.updateSettings(func(s *settings.Settings) {
		s.AppEnhancement.Browsers = []settings.Browser{{BundleID: "org.example.browser"}}
	})
	if !sc.IsBrowser("org.example.browser") {
		t.Error("custom browser")
	}
	if u, err := sc.URL(context.Background(), chromeApp); err != nil || u != "https://github.com/x" || !a.urlReads[chromeApp.BundleID].ok {
		t.Errorf("chrome %q %v %+v", u, err, a.urlReads)
	}
	if u, err := sc.URL(context.Background(), proto.App{PID: 902, BundleID: "com.apple.Safari"}); err == nil || u != "" || a.urlReads["com.apple.Safari"].ok {
		t.Errorf("safari %q %v", u, err)
	}
	var _ session.SceneConfig = *sc
}

// appEnhanceShots renders the App enhancement page with groups, its
// dialogs, and the whole page in a tall window (TestSnapshots).
func appEnhanceShots(a *app, fs *fakeSupervisor, tt *ui.Tester, save func(string)) {
	a.clearNotices() // the README shows the page without the services' card
	browserURLs(fs, map[string]string{chromeApp.BundleID: "https://github.com/hehehai/voxtnew/pulls"})
	a.setRules(sampleRules())
	a.urlReads["com.google.Chrome"] = urlRead{ok: true}
	a.urlReads["com.apple.Safari"] = urlRead{err: "no web area"}
	a.helperNotified(appActivated(chromeApp))
	a.aeUI.sel = "g-chat"
	a.navigate(appRulesPath)
	save("page-app-enhancement-group")
	a.aeUI.sel = "g-code"
	save("page-app-enhancement-websites")
	w, h := snapshotSize()
	tt.SetSize(w, 1500)
	a.aeUI.sel = "g-chat"
	save("page-app-enhancement-full")
	tt.SetSize(w, h)
	a.aeUI.editing = true
	save("app-enhancement-rule")
	a.aeUI.appsOpen = true
	a.loadApps()
	save("app-enhancement-apps")
	a.aeUI.appsOpen, a.aeUI.editing = false, false
	a.aeUI.browsersOpen = true
	save("app-enhancement-browsers")
	a.aeUI.browsersOpen = false
	a.updateSettings(func(s *settings.Settings) { s.AppEnhancement.Enabled = false })
	save("page-app-enhancement-off")
	a.updateSettings(func(s *settings.Settings) { s.AppEnhancement.Enabled = true })
}

// TestAppEnhancementLayout: the chosen rule is under the list, inside the window.
func TestAppEnhancementLayout(t *testing.T) {
	for _, size := range [][2]int{{windowWidth, windowHeight}, {windowMinWidth, windowMinHeight}} {
		for _, lang := range []string{"en", "zh-Hans"} {
			a, _, tt := newTestApp(t)
			tt.SetSize(size[0], size[1])
			if lang != "en" {
				a.updateSettings(func(s *settings.Settings) { s.General.Language = lang })
			}
			a.setRules(sampleRules())
			a.navigate(appRulesPath)
			frames(tt)
			add, ok1 := tt.Find(i18n.T("New rule…"))
			row, ok2 := tt.Find("Code review")
			edit, ok3 := tt.Find(i18n.T("Then press"))
			if !ok1 || !ok2 || !ok3 {
				t.Fatalf("%v %s: New rule %v, a rule %v, its details %v", size, lang, ok1, ok2, ok3)
			}
			if add.X+add.W > float32(size[0]) || add.Y > row.Y {
				t.Errorf("%v %s: New rule at %+v, the list's row at %+v", size, lang, add, row)
			}
			if edit.X+edit.W > float32(size[0]) || edit.Y < row.Y {
				t.Errorf("%v %s: the details at %+v, the list's row at %+v", size, lang, edit, row)
			}
		}
	}
}

// TestAppRuleStartsWithLastApp: a new rule starts with the app used last.
func TestAppRuleStartsWithLastApp(t *testing.T) {
	a, _, tt := aeTester(t)
	a.helperNotified(appActivated(slackApp))
	if got := a.aePrev.app.BundleID; got != slackApp.BundleID {
		t.Errorf("the page is on %q, not the app just used", got)
	}
	frames(tt)
	click(t, tt, "New rule…")
	if !has(tt, "Starts with the app you used last: Slack") {
		t.Fatalf("sheet %q", firstTexts(tt))
	}
	click(t, tt, "Add rule")
	if g := storedRules(t, a).Groups[0]; g.Name != "Slack" || !g.HasApp(slackApp.BundleID) {
		t.Errorf("stored %+v", g)
	}
}

// Windows has no Command key: the menu must not offer Win+Enter, but a rule
// that saved Command+Return still shows what it presses.
func TestAppEnhancementAutoKeysOnWindows(t *testing.T) {
	if slices.Contains(autoKeysOn("windows"), "Command+Return") {
		t.Errorf("windows offers Command+Return: %v", autoKeysOn("windows"))
	}
	if !slices.Contains(autoKeysOn("windows"), "Control+Return") {
		t.Errorf("windows does not offer Control+Return: %v", autoKeysOn("windows"))
	}
	if !slices.Equal(autoKeysOn("darwin"), autoKeys) {
		t.Errorf("darwin offers %v, want %v", autoKeysOn("darwin"), autoKeys)
	}
	if !slices.Contains(autoKeys, "Command+Return") {
		t.Errorf("autoKeysOn changed the Mac list: %v", autoKeys)
	}
	translator := i18n.NewTranslator("en")
	values := func(current string) []string {
		var got []string
		for _, option := range buildAppEnhancementAutoKey(translator, current, appEnhancementViewStateInput{}).Options {
			got = append(got, option.Value)
		}
		return got
	}
	if runtime.GOOS == "windows" {
		if got := values("Return"); slices.Contains(got, "Command+Return") {
			t.Errorf("menu offers Command+Return on windows: %v", got)
		}
	}
	if got := values("Command+Return"); !slices.Contains(got, "Command+Return") {
		t.Errorf("a saved Command+Return is not in the menu: %v", got)
	}
}

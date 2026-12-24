package main

import (
	"cmp"
	"slices"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type appEnhancementCatalog struct {
	apps          []proto.AppInfo
	loading       bool
	err           string
	helperStopped bool
	seq           int
}

type appEnhancementModelKey struct {
	locale, readError, selected, browsers string
	urlReads                              string
	rulesSeq, catalogSeq, previewSeq      int
	enabled, helperReady                  bool
	draft                                 *appRuleDraft
	draftSeq                              int
	previewApp                            proto.App
	previewReading, previewRead           bool
	previewURL, previewErr                string
	appsLoading, appsHelperStopped        bool
	appsError                             string
	appsOpen                              bool
	appsQuery, bundleInput                string
	browsersOpen                          bool
	browserIDInput, browserNameInput      string
	deleteAsk                             bool
	urlInput, urlError                    string
	autoKeyCustom                         bool
	autoKeyText, autoKeyError             string
}

type appEnhancementModelCache struct {
	valid bool
	key   appEnhancementModelKey
	state appEnhancementViewState
}

func (a *app) aeShown() { a.refreshPreview(true) }

func (a *app) aeGroup() (appctx.Group, int) {
	for index, group := range a.aeRules.Groups {
		if group.ID == a.aeUI.sel {
			return group, index
		}
	}
	if len(a.aeRules.Groups) > 0 {
		a.aeUI.sel = a.aeRules.Groups[0].ID
		return a.aeRules.Groups[0], 0
	}
	return appctx.Group{}, -1
}

// The rule's sheet changes a draft: Done saves it, and closing the sheet any
// other way leaves the rules as they were.
type appRuleDraft struct {
	group appctx.Group
	isNew bool
	seq   int // counts the changes, for the view state's cache
}

func (a *app) syncRuleDraft() {
	if !a.aeUI.editing {
		a.aeDraft = nil
		return
	}
	if a.aeDraft != nil {
		return
	}
	if group, index := a.aeGroup(); index >= 0 {
		a.aeDraft = &appRuleDraft{group: cloneRules(appctx.Rules{Groups: []appctx.Group{group}}).Groups[0]}
		a.aeUI.editFor = ""
		return
	}
	a.aeUI.editing = false
}

func (a *app) saveAppEnhancementGroup() {
	a.syncRuleDraft()
	draft := a.aeDraft
	if draft == nil {
		return
	}
	a.aeUI.editing, a.aeDraft = false, nil
	if draft.isNew {
		rules := cloneRules(a.aeRules)
		rules.Groups = append(rules.Groups, draft.group)
		a.setRules(rules)
		a.aeUI.sel = draft.group.ID
		a.toast(i18n.T("Rule added"))
		return
	}
	a.updateGroup(draft.group.ID, func(group *appctx.Group) { *group = draft.group })
}

func (a *app) updateGroup(id string, change func(*appctx.Group)) {
	if a.aeDraft != nil && a.aeDraft.group.ID == id {
		change(&a.aeDraft.group)
		a.aeDraft.seq++
		return
	}
	rules := cloneRules(a.aeRules)
	for index := range rules.Groups {
		if rules.Groups[index].ID == id {
			change(&rules.Groups[index])
		}
	}
	a.setRules(rules)
}

func (a *app) appEnhancementModel() appEnhancementViewState {
	a.syncRuleDraft()
	group, index := a.aeGroup()
	if index < 0 && a.aeDraft == nil {
		a.aeUI.appsOpen, a.aeUI.delAsk = false, false
	}
	selected := ""
	if index >= 0 {
		selected = group.ID
	}
	previewApp, helperReady := a.previewApp(), a.helperReady()
	key := appEnhancementModelKey{
		locale: i18n.Locale(), readError: a.aeErr, selected: selected, browsers: appEnhancementBrowsersKey(a.prefs.AppEnhancement.Browsers),
		rulesSeq: a.aeSaveSeq, catalogSeq: a.aeCatalog.seq, previewSeq: a.aePrev.seq,
		enabled: a.prefs.AppEnhancement.Enabled, helperReady: helperReady,
		previewApp: previewApp, previewReading: a.aePrev.reading, previewRead: a.aePrev.read,
		previewURL: a.aePrev.url, previewErr: a.aePrev.err,
		appsLoading: a.aeCatalog.loading, appsHelperStopped: a.aeCatalog.helperStopped, appsError: a.aeCatalog.err,
		appsOpen: a.aeUI.appsOpen, appsQuery: a.aeUI.appsQuery, bundleInput: a.aeUI.bundleIn,
		browsersOpen: a.aeUI.browsersOpen, browserIDInput: a.aeUI.brID, browserNameInput: a.aeUI.brName,
		deleteAsk: a.aeUI.delAsk, urlInput: a.aeUI.urlIn, urlError: a.aeUI.urlErr,
		autoKeyCustom: a.aeUI.keyCustom, autoKeyText: a.aeUI.keyText, autoKeyError: a.aeUI.keyErr,
	}
	if a.aeDraft != nil {
		key.draft, key.draftSeq = a.aeDraft, a.aeDraft.seq
	}
	if a.aeUI.browsersOpen {
		key.urlReads = appEnhancementURLReadsKey(a.urlReads)
	}
	if a.aeCache.valid && a.aeCache.key == key {
		return a.aeCache.state
	}
	state := buildAppEnhancementViewState(i18n.CurrentTranslator(), appEnhancementViewStateInput{
		Draft:   a.aeDraft,
		Enabled: a.prefs.AppEnhancement.Enabled, Error: a.aeErr, Rules: a.aeRules, SelectedID: selected, EditorGroupID: a.aeUI.editFor,
		CustomBrowsers: a.prefs.AppEnhancement.Browsers, PreviewApp: previewApp, Preview: a.aePrev,
		HelperReady: helperReady, Apps: a.aeCatalog.apps, URLReads: a.urlReads,
		AppsLoading: a.aeCatalog.loading, AppsError: a.aeCatalog.err, AppsHelperStopped: a.aeCatalog.helperStopped,
		AppsOpen: a.aeUI.appsOpen, AppsQuery: a.aeUI.appsQuery, BundleInput: a.aeUI.bundleIn,
		BrowsersOpen: a.aeUI.browsersOpen, BrowserIDInput: a.aeUI.brID, BrowserNameInput: a.aeUI.brName,
		DeleteAsk: a.aeUI.delAsk, URLInput: a.aeUI.urlIn, URLError: a.aeUI.urlErr,
		AutoKeyCustom: a.aeUI.keyCustom, AutoKeyText: a.aeUI.keyText, AutoKeyError: a.aeUI.keyErr,
	})
	a.aeCache = appEnhancementModelCache{valid: true, key: key, state: state}
	return state
}

func appEnhancementBrowsersKey(browsers []settings.Browser) string {
	var key strings.Builder
	for _, browser := range browsers {
		key.WriteString(browser.BundleID)
		key.WriteByte(0)
		key.WriteString(browser.Name)
		key.WriteByte(1)
	}
	return key.String()
}

func appEnhancementURLReadsKey(reads map[string]urlRead) string {
	ids := make([]string, 0, len(reads))
	for id := range reads {
		ids = append(ids, id)
	}
	slices.Sort(ids)
	var key strings.Builder
	for _, id := range ids {
		read := reads[id]
		key.WriteString(id)
		key.WriteByte(0)
		key.WriteString(read.err)
		key.WriteByte(0)
		key.WriteString(read.at.String())
		key.WriteByte(0)
		if read.ok {
			key.WriteByte(1)
		} else {
			key.WriteByte(0)
		}
	}
	return key.String()
}

func (a *app) addAppEnhancementGroup() {
	group := appctx.NewGroup(newGroupID(), i18n.T("Rule %d", len(a.aeRules.Groups)+1))
	if app := a.previewApp(); app.BundleID != "" {
		group.Name = cmp.Or(app.Name, group.Name)
		group.Apps = []appctx.App{{BundleID: app.BundleID, Name: app.Name}}
	}
	a.aeDraft = &appRuleDraft{group: group, isNew: true}
	a.aeUI.editing, a.aeUI.editFor = true, ""
}

// duplicateAppEnhancementGroup puts a copy of the rule after it and
// chooses the copy.
func (a *app) duplicateAppEnhancementGroup(id string) {
	rules := cloneRules(a.aeRules)
	index := slices.IndexFunc(rules.Groups, func(group appctx.Group) bool { return group.ID == id })
	if index < 0 {
		return
	}
	group := cloneRules(appctx.Rules{Groups: rules.Groups[index : index+1]}).Groups[0]
	group.ID, group.Name = newGroupID(), i18n.T("%s copy", group.Name)
	rules.Groups = slices.Insert(rules.Groups, index+1, group)
	a.setRules(rules)
	a.aeUI.sel, a.aeUI.editFor = group.ID, ""
}

func (a *app) deleteAppEnhancementGroup(id string) {
	rules := cloneRules(a.aeRules)
	rules.Groups = slices.DeleteFunc(rules.Groups, func(group appctx.Group) bool { return group.ID == id })
	a.setRules(rules)
	a.aeUI.sel, a.aeUI.editFor = "", ""
	a.aeUI.urlIn, a.aeUI.urlErr = "", ""
	a.aeUI.keyCustom, a.aeUI.keyText, a.aeUI.keyErr = false, "", ""
	a.toast(i18n.T("Rule deleted"))
}

func (a *app) openAppEnhancementApps() {
	a.aeUI.appsOpen, a.aeUI.appsQuery, a.aeUI.bundleIn = true, "", ""
	a.loadApps()
}

func (a *app) openAppEnhancementBrowsers() {
	a.aeUI.browsersOpen = true
	if len(a.aeCatalog.apps) == 0 {
		a.loadApps()
	}
}

func (a *app) loadApps() {
	a.aeCatalog.seq++
	sequence := a.aeCatalog.seq
	if !a.helperReady() {
		a.aeCatalog.loading = false
		a.aeCatalog.helperStopped = true
		a.aeCatalog.err = i18n.T("The helper is not running. Add an app by its bundle ID instead.")
		return
	}
	a.aeCatalog.loading, a.aeCatalog.err, a.aeCatalog.helperStopped = true, "", false
	helperCall(a, proto.MethodAppList, proto.AppListParams{Installed: true}, 10*time.Second, func(result proto.AppListResult, err error) {
		a.finishAppList(sequence, result, err)
	})
}

func (a *app) finishAppList(sequence int, result proto.AppListResult, err error) {
	if a.aeCatalog.seq != sequence {
		return
	}
	a.aeCatalog.loading = false
	if err != nil {
		a.aeCatalog.err = err.Error()
		return
	}
	a.aeCatalog.apps = slices.DeleteFunc(result.Apps, func(info proto.AppInfo) bool {
		return isSelf(proto.App{PID: info.PID, BundleID: info.BundleID})
	})
}

func (a *app) setAppEnhancementGroupName(id, name string) {
	a.updateGroup(id, func(group *appctx.Group) { group.Name = name })
}

func (a *app) setAppEnhancementGroupEnabled(id string, on bool) {
	a.updateGroup(id, func(group *appctx.Group) { group.Enabled = on })
}

func (a *app) setAppEnhancementGroupFeature(id, feature string, on bool) {
	a.updateGroup(id, func(group *appctx.Group) {
		switch feature {
		case appctx.Translate:
			group.Features.Translate = on
		case appctx.Rewrite:
			group.Features.Rewrite = on
		default:
			group.Features.Transcribe = on
		}
	})
}

func (a *app) setAppEnhancementGroupPrompt(id, prompt string) {
	a.updateGroup(id, func(group *appctx.Group) { group.Prompt = prompt })
}

func (a *app) setAppEnhancementGroupTranscribeCleanup(id, value string) {
	a.updateGroup(id, func(group *appctx.Group) {
		switch value {
		case string(appctx.CleanupOn):
			group.TranscribeCleanup = appctx.CleanupOn
		case string(appctx.CleanupOff):
			group.TranscribeCleanup = appctx.CleanupOff
		default:
			group.TranscribeCleanup = appctx.CleanupDefault
		}
	})
}

func (a *app) toggleAppEnhancementApp(bundleID string) {
	if a.aeDraft == nil {
		return
	}
	id := a.aeDraft.group.ID
	var info proto.AppInfo
	for _, candidate := range a.aeCatalog.apps {
		if strings.EqualFold(candidate.BundleID, bundleID) {
			info = candidate
			break
		}
	}
	a.updateGroup(id, func(group *appctx.Group) {
		if group.HasApp(bundleID) {
			group.Apps = slices.DeleteFunc(group.Apps, func(app appctx.App) bool { return strings.EqualFold(app.BundleID, bundleID) })
			return
		}
		group.Apps = append(group.Apps, appctx.App{BundleID: bundleID, Name: info.Name})
	})
}

func (a *app) removeAppEnhancementApp(id, bundleID string) {
	a.updateGroup(id, func(group *appctx.Group) {
		group.Apps = slices.DeleteFunc(group.Apps, func(app appctx.App) bool { return strings.EqualFold(app.BundleID, bundleID) })
	})
}

func (a *app) addAppEnhancementBundle(id, bundleID string) {
	bundleID = strings.TrimSpace(bundleID)
	if bundleID == "" || strings.ContainsAny(bundleID, " /") {
		return
	}
	a.updateGroup(id, func(group *appctx.Group) {
		if !group.HasApp(bundleID) {
			group.Apps = append(group.Apps, appctx.App{BundleID: bundleID})
		}
	})
	a.aeUI.bundleIn = ""
}

func (a *app) addAppEnhancementURL(id, pattern string) {
	pattern = strings.TrimSpace(pattern)
	if pattern == "" {
		return
	}
	if a.aeDraft == nil {
		return
	}
	if errorText := appEnhancementURLError(i18n.CurrentTranslator(), a.aeDraft.group, pattern); errorText != "" {
		a.aeUI.urlErr = errorText
		return
	}
	a.updateGroup(id, func(group *appctx.Group) { group.URLs = append(group.URLs, pattern) })
	a.aeUI.urlIn, a.aeUI.urlErr = "", ""
}

func (a *app) removeAppEnhancementURL(id string, index int) {
	a.updateGroup(id, func(group *appctx.Group) {
		if index < len(group.URLs) {
			group.URLs = slices.Delete(group.URLs, index, index+1)
		}
	})
}

func (a *app) setAppEnhancementAutoKey(id, keys string) {
	a.aeUI.keyCustom, a.aeUI.keyErr = false, ""
	a.updateGroup(id, func(group *appctx.Group) { group.AutoKey = keys })
}

func (a *app) commitAppEnhancementCustomAutoKey(id, keys string) {
	if errorText := appEnhancementCustomAutoKeyError(i18n.CurrentTranslator(), keys); errorText != "" {
		a.aeUI.keyErr = errorText
		return
	}
	canonical := appctx.CanonicalAutoKey(keys)
	a.aeUI.keyErr, a.aeUI.keyCustom, a.aeUI.keySel = "", false, appEnhancementKeyLabel(i18n.CurrentTranslator(), canonical)
	a.updateGroup(id, func(group *appctx.Group) { group.AutoKey = canonical })
}

func (a *app) addAppEnhancementBrowser(bundleID, name string) {
	bundleID, name = strings.TrimSpace(bundleID), strings.TrimSpace(name)
	if bundleID == "" || strings.ContainsAny(bundleID, " /") || appctx.IsBrowser(bundleID, a.prefs.AppEnhancement.Browsers) {
		return
	}
	a.updateSettings(func(current *settings.Settings) {
		current.AppEnhancement.Browsers = append(slices.Clone(current.AppEnhancement.Browsers), settings.Browser{BundleID: bundleID, Name: name})
	})
	a.aeUI.brID, a.aeUI.brName = "", ""
}

func (a *app) removeAppEnhancementBrowser(bundleID string) {
	a.updateSettings(func(current *settings.Settings) {
		current.AppEnhancement.Browsers = slices.DeleteFunc(slices.Clone(current.AppEnhancement.Browsers), func(browser settings.Browser) bool {
			return strings.EqualFold(browser.BundleID, bundleID)
		})
	})
}

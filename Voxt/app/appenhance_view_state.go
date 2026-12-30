package main

import (
	"cmp"
	"runtime"
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

type appEnhancementIconRef struct {
	BundleID string `json:"bundle_id"`
	Name     string `json:"name,omitempty"`
	Path     string `json:"path,omitempty"`
}

type appEnhancementGroupRow struct {
	ID       string `json:"id"`
	Name     string `json:"name"`
	Summary  string `json:"summary"`
	Enabled  bool   `json:"enabled"`
	Selected bool   `json:"selected"`
	Matches  bool   `json:"matches"`
}

type appEnhancementFeatureOption struct {
	ID      string `json:"id"`
	Label   string `json:"label"`
	Checked bool   `json:"checked"`
}

type appEnhancementAppRow struct {
	Ref     appEnhancementIconRef `json:"ref"`
	Browser bool                  `json:"browser"`
}

type appEnhancementURLRow struct {
	Text        string `json:"text"`
	Canonical   string `json:"canonical,omitempty"`
	Warning     string `json:"warning,omitempty"`
	WarningCode string `json:"warning_code,omitempty"`
}

type appEnhancementAutoKeyOption struct {
	Label string `json:"label"`
	Value string `json:"value"`
}

type appEnhancementAutoKey struct {
	Options      []appEnhancementAutoKeyOption `json:"options"`
	Value        string                        `json:"value"`
	CurrentLabel string                        `json:"current_label"`
	CustomLabel  string                        `json:"custom_label"`
	Custom       bool                          `json:"custom"`
	Text         string                        `json:"text"`
	Error        string                        `json:"error,omitempty"`
	ErrorCode    string                        `json:"error_code,omitempty"`
}

type appEnhancementGroupDetail struct {
	ID       string                        `json:"id"`
	Name     string                        `json:"name"`
	Enabled  bool                          `json:"enabled"`
	Prompt   string                        `json:"prompt"`
	Features []appEnhancementFeatureOption `json:"features"`
	Apps     []appEnhancementAppRow        `json:"apps"`
	URLs     []appEnhancementURLRow        `json:"urls"`
	URLInput string                        `json:"url_input"`
	URLError string                        `json:"url_error,omitempty"`
	AutoKey  appEnhancementAutoKey         `json:"auto_key"`
	// TranscribeCleanup is "default", "on" or "off" when the group applies
	// to Transcribe; empty hides the clean-up row.
	TranscribeCleanup string `json:"transcribe_cleanup,omitempty"`
	// Title, Where and Facts are the rule as the page reads it out.
	Title string               `json:"title"`
	Where string               `json:"where"`
	Use   string               `json:"use"` // the features it is for, in words
	Facts []appEnhancementFact `json:"facts"`
}

// appEnhancementEditor is the rule in the sheet, as it is changed there.
type appEnhancementEditorState struct {
	appEnhancementGroupDetail
	Heading string `json:"heading"`
	Sub     string `json:"sub,omitempty"`
	New     bool   `json:"new,omitempty"`
	// PromptPlaceholder is an example, shown while the instruction is empty.
	PromptPlaceholder string `json:"prompt_placeholder"`
}

type appEnhancementFact struct {
	Name string `json:"name"`
	Text string `json:"text"`
}

type appEnhancementAppChoice struct {
	Ref     appEnhancementIconRef `json:"ref"`
	Running bool                  `json:"running"`
	Member  bool                  `json:"member"`
}

type appEnhancementAppsDialog struct {
	GroupID     string                    `json:"group_id"`
	Title       string                    `json:"title"`
	Loading     bool                      `json:"loading"`
	Error       string                    `json:"error,omitempty"`
	Rows        []appEnhancementAppChoice `json:"rows"`
	HasCatalog  bool                      `json:"has_catalog"`
	NoMatches   bool                      `json:"no_matches"`
	Query       string                    `json:"query"`
	BundleInput string                    `json:"bundle_input"`
}

type appEnhancementBrowserRow struct {
	Ref        appEnhancementIconRef `json:"ref"`
	Custom     bool                  `json:"custom"`
	Engine     string                `json:"engine"`
	StatusText string                `json:"status_text"`
	StatusTone string                `json:"status_tone"`
}

type appEnhancementBrowsersDialog struct {
	Rows        []appEnhancementBrowserRow `json:"rows"`
	OthersText  string                     `json:"others_text,omitempty"`
	BundleInput string                     `json:"bundle_input"`
	NameInput   string                     `json:"name_input"`
	AddDisabled bool                       `json:"add_disabled"`
}

type appEnhancementDeleteDialog struct {
	GroupID string `json:"group_id"`
	Title   string `json:"title"`
}

type appEnhancementViewState struct {
	Enabled     bool                          `json:"enabled"`
	EnabledText string                        `json:"enabled_text"`
	Error       string                        `json:"error,omitempty"`
	Selected    string                        `json:"selected"`
	Groups      []appEnhancementGroupRow      `json:"groups"`
	Detail      *appEnhancementGroupDetail    `json:"detail,omitempty"`
	Editor      *appEnhancementEditorState    `json:"editor,omitempty"`
	Apps        *appEnhancementAppsDialog     `json:"apps,omitempty"`
	Browsers    *appEnhancementBrowsersDialog `json:"browsers,omitempty"`
	Delete      *appEnhancementDeleteDialog   `json:"delete,omitempty"`
}

type appEnhancementViewStateInput struct {
	Draft             *appRuleDraft
	Enabled           bool
	Error             string
	Rules             appctx.Rules
	SelectedID        string
	EditorGroupID     string
	CustomBrowsers    []settings.Browser
	PreviewApp        proto.App
	Preview           aePreview
	HelperReady       bool
	Apps              []proto.AppInfo
	URLReads          map[string]urlRead
	AppsLoading       bool
	AppsError         string
	AppsHelperStopped bool
	AppsOpen          bool
	AppsQuery         string
	BundleInput       string
	BrowsersOpen      bool
	BrowserIDInput    string
	BrowserNameInput  string
	DeleteAsk         bool
	URLInput          string
	URLError          string
	AutoKeyCustom     bool
	AutoKeyText       string
	AutoKeyError      string
}

var autoKeys = []string{"Return", "Command+Return", "Shift+Return", "Control+Return", "Option+Return"}

// autoKeysOn is the keys the menu offers on goos. Windows has no Command
// key: Command+Return would press the Windows key with Enter, and Ctrl+Enter,
// Windows's send key, is in the list already.
func autoKeysOn(goos string) []string {
	if goos != "windows" {
		return autoKeys
	}
	return slices.DeleteFunc(slices.Clone(autoKeys), func(keys string) bool { return keys == "Command+Return" })
}

func buildAppEnhancementViewState(translator *i18n.Translator, input appEnhancementViewStateInput) appEnhancementViewState {
	state := appEnhancementViewState{Enabled: input.Enabled, EnabledText: translator.T("Off"), Error: input.Error, Selected: input.SelectedID}
	if input.Enabled {
		state.EnabledText = translator.T("On")
	}
	var selected *appctx.Group
	for index := range input.Rules.Groups {
		group := &input.Rules.Groups[index]
		if group.ID == input.SelectedID {
			selected = group
			break
		}
	}
	if selected == nil && len(input.Rules.Groups) > 0 {
		selected = &input.Rules.Groups[0]
		state.Selected = selected.ID
	}
	match := appEnhancementPreviewMatch(input)
	state.Groups = make([]appEnhancementGroupRow, len(input.Rules.Groups))
	for index, group := range input.Rules.Groups {
		name := group.Name
		if name == "" {
			name = translator.T("Untitled")
		}
		state.Groups[index] = appEnhancementGroupRow{
			ID: group.ID, Name: name, Summary: appEnhancementGroupSummary(translator, group),
			Enabled: group.Enabled, Selected: selected != nil && group.ID == selected.ID, Matches: match.GroupID() == group.ID,
		}
	}
	if selected != nil {
		detail := appEnhancementDetailOf(translator, *selected, input)
		state.Detail = &detail
	}
	if draft := input.Draft; draft != nil {
		editor := appEnhancementEditorState{appEnhancementGroupDetail: appEnhancementDetailOf(translator, draft.group, input), New: draft.isNew, PromptPlaceholder: appRulePlaceholder(translator)}
		hasApps := len(draft.group.Apps)+len(draft.group.URLs) > 0
		switch {
		case draft.isNew:
			editor.Heading = translator.T("New app rule")
			if hasApps {
				editor.Sub = translator.T("Starts with the app you used last: %s", editor.Where)
			}
		default:
			editor.Heading = editor.Title
			if hasApps {
				editor.Sub = translator.T("Works when you use %s", editor.Where)
			}
		}
		state.Editor = &editor
		if input.AppsOpen {
			apps := buildAppEnhancementAppsDialog(translator, input, draft.group)
			state.Apps = &apps
		}
	}
	if input.BrowsersOpen {
		browsers := buildAppEnhancementBrowsersDialog(translator, input)
		state.Browsers = &browsers
	}
	if input.DeleteAsk && selected != nil {
		state.Delete = &appEnhancementDeleteDialog{GroupID: selected.ID, Title: translator.T("Delete “%s”?", selected.Name)}
	}
	return state
}

// appEnhancementDetailOf is group's detail; what is typed in the sheet
// belongs to the group it was typed for.
func appEnhancementDetailOf(translator *i18n.Translator, group appctx.Group, input appEnhancementViewStateInput) appEnhancementGroupDetail {
	if input.EditorGroupID != group.ID {
		input.URLInput, input.URLError = "", ""
		input.AutoKeyCustom, input.AutoKeyError = false, ""
		input.AutoKeyText = group.AutoKey
	}
	return buildAppEnhancementGroupDetail(translator, group, input)
}

func appEnhancementPreviewMatch(input appEnhancementViewStateInput) appctx.Match {
	browser := appctx.IsBrowserApp(input.PreviewApp.BundleID, input.PreviewApp.Name, "", input.CustomBrowsers)
	context := appctx.Context{App: input.PreviewApp, Browser: browser}
	if browser && input.Preview.app == input.PreviewApp {
		context.URL = input.Preview.url
	}
	return appctx.Resolve(input.Rules, context, appctx.Transcribe)
}

// appEnhancementGroupSummary names a rule's apps and websites.
func appEnhancementGroupSummary(translator *i18n.Translator, group appctx.Group) string {
	var parts []string
	for _, app := range group.Apps {
		parts = append(parts, cmp.Or(app.Name, app.BundleID))
	}
	parts = append(parts, group.URLs...)
	if len(parts) == 0 {
		return translator.T("No apps yet")
	}
	return strings.Join(parts, translator.T(", "))
}

func buildAppEnhancementGroupDetail(translator *i18n.Translator, group appctx.Group, input appEnhancementViewStateInput) appEnhancementGroupDetail {
	detail := appEnhancementGroupDetail{
		ID: group.ID, Name: group.Name, Enabled: group.Enabled, Prompt: group.Prompt,
		Features: []appEnhancementFeatureOption{
			{ID: appctx.Transcribe, Label: translator.T("Transcribe"), Checked: group.Features.Transcribe},
			{ID: appctx.Translate, Label: translator.T("Translate"), Checked: group.Features.Translate},
			{ID: appctx.Rewrite, Label: translator.T("Rewrite"), Checked: group.Features.Rewrite},
		},
		URLInput: input.URLInput, URLError: input.URLError,
		Apps: make([]appEnhancementAppRow, len(group.Apps)), URLs: make([]appEnhancementURLRow, len(group.URLs)),
	}
	for index, app := range group.Apps {
		name := app.Name
		if name == "" {
			name = app.BundleID
		}
		path := appEnhancementPath(input.Apps, app.BundleID)
		detail.Apps[index] = appEnhancementAppRow{
			Ref:     appEnhancementIconRef{BundleID: app.BundleID, Name: name, Path: path},
			Browser: appctx.IsBrowserApp(app.BundleID, app.Name, path, input.CustomBrowsers),
		}
	}
	for index, pattern := range group.URLs {
		row := appEnhancementURLRow{Text: pattern}
		if err := appctx.CheckPattern(pattern); err != nil {
			row.Warning = uitext.PatternErrorTextFor(translator, err)
			row.WarningCode = appEnhancementPatternErrorCode(err)
		} else if canonical := appctx.CanonicalPattern(pattern); canonical != strings.ToLower(strings.TrimSpace(pattern)) {
			row.Canonical = translator.T("matches %s", canonical)
		}
		detail.URLs[index] = row
	}
	detail.AutoKey = buildAppEnhancementAutoKey(translator, group.AutoKey, input)
	if group.Features.Transcribe {
		detail.TranscribeCleanup = string(group.TranscribeCleanup)
		if detail.TranscribeCleanup == "" {
			detail.TranscribeCleanup = "default"
		}
	}
	detail.Title, detail.Where = group.Name, appEnhancementGroupSummary(translator, group)
	if detail.Title == "" {
		detail.Title = translator.T("Untitled")
	}
	detail.Use = appEnhancementUse(translator, detail.Features)
	detail.Facts = appEnhancementFacts(translator, detail)
	return detail
}

func appEnhancementFacts(translator *i18n.Translator, detail appEnhancementGroupDetail) []appEnhancementFact {
	facts := []appEnhancementFact{{translator.T("Instruction"), appEnhancementQuoted(translator, detail.Prompt)}, {translator.T("Use for"), detail.Use}}
	switch detail.TranscribeCleanup {
	case "default":
		facts = append(facts, appEnhancementFact{translator.T("LLM polish"), translator.T("Same as Transcribe")})
	case "on":
		facts = append(facts, appEnhancementFact{translator.T("LLM polish"), translator.T("Always")})
	case "off":
		facts = append(facts, appEnhancementFact{translator.T("LLM polish"), translator.T("Never")})
	}
	rule := translator.T("On")
	if !detail.Enabled {
		rule = translator.T("Off")
	}
	return append(facts, appEnhancementFact{translator.T("Then press"), detail.AutoKey.CurrentLabel}, appEnhancementFact{translator.X("whether an app rule is on", "Rule"), rule})
}

// appEnhancementQuoted is a rule's instruction as the page reads it out.
func appEnhancementQuoted(translator *i18n.Translator, instruction string) string {
	if instruction = strings.TrimSpace(instruction); instruction == "" {
		return translator.X("setting left empty", "None")
	}
	return translator.T("“%s”", instruction)
}

func appEnhancementUse(translator *i18n.Translator, features []appEnhancementFeatureOption) string {
	var uses []string
	for _, feature := range features {
		if feature.Checked {
			uses = append(uses, feature.Label)
		}
	}
	if len(uses) == 0 {
		return translator.T("No feature yet")
	}
	return strings.Join(uses, translator.T(", "))
}

// appEnhancementKeyLabel is the key a rule presses: "Nothing", "Return", "⌘Return".
func appEnhancementKeyLabel(translator *i18n.Translator, keys string) string {
	switch appctx.CanonicalAutoKey(keys) {
	case "":
		return translator.X("no key is pressed", "Nothing")
	case "Return":
		return translator.X("the key", "Return")
	case "Command+Return":
		if runtime.GOOS == "windows" {
			break
		}
		return "⌘" + translator.X("the key", "Return")
	}
	return uitext.AutoKeyLabelFor(translator, keys)
}

func buildAppEnhancementAutoKey(translator *i18n.Translator, current string, input appEnhancementViewStateInput) appEnhancementAutoKey {
	text := input.AutoKeyText
	if !input.AutoKeyCustom && text == "" {
		text = current
	}
	state := appEnhancementAutoKey{
		Value: current, CurrentLabel: appEnhancementKeyLabel(translator, current), CustomLabel: translator.T("Custom…"),
		Custom: input.AutoKeyCustom, Text: text, Error: input.AutoKeyError,
	}
	if state.Error != "" {
		state.ErrorCode = "autoKey"
	}
	state.Options = append(state.Options, appEnhancementAutoKeyOption{Label: appEnhancementKeyLabel(translator, "")})
	offered := autoKeysOn(runtime.GOOS)
	for _, keys := range offered {
		state.Options = append(state.Options, appEnhancementAutoKeyOption{Label: appEnhancementKeyLabel(translator, keys), Value: keys})
	}
	canonical := appctx.CanonicalAutoKey(current)
	if canonical != "" && !slices.Contains(offered, canonical) {
		state.Options = append(state.Options, appEnhancementAutoKeyOption{Label: appEnhancementKeyLabel(translator, canonical), Value: canonical})
	}
	state.Options = append(state.Options, appEnhancementAutoKeyOption{Label: state.CustomLabel})
	return state
}

func buildAppEnhancementAppsDialog(translator *i18n.Translator, input appEnhancementViewStateInput, selected appctx.Group) appEnhancementAppsDialog {
	errorText := input.AppsError
	if input.AppsHelperStopped {
		errorText = translator.T("The helper is not running. Add an app by its bundle ID instead.")
	}
	state := appEnhancementAppsDialog{
		GroupID: selected.ID, Title: translator.T("Apps and websites for %s", selected.Name), Loading: input.AppsLoading, Error: errorText,
		HasCatalog: len(input.Apps) > 0, Query: input.AppsQuery, BundleInput: input.BundleInput,
	}
	apps := slices.Clone(input.Apps)
	slices.SortStableFunc(apps, func(left, right proto.AppInfo) int {
		switch {
		case left.Running == right.Running:
			return 0
		case left.Running:
			return -1
		}
		return 1
	})
	for _, app := range apps {
		state.Rows = append(state.Rows, appEnhancementAppChoice{
			Ref: appEnhancementIconRef{BundleID: app.BundleID, Name: app.Name, Path: app.Path}, Running: app.Running, Member: selected.HasApp(app.BundleID),
		})
	}
	state.Rows = filterAppEnhancementApps(state.Rows, input.AppsQuery)
	state.NoMatches = len(state.Rows) == 0 && !state.Loading && state.HasCatalog
	return state
}

func filterAppEnhancementApps(rows []appEnhancementAppChoice, query string) []appEnhancementAppChoice {
	query = strings.ToLower(strings.TrimSpace(query))
	if query == "" {
		return rows
	}
	filtered := make([]appEnhancementAppChoice, 0, len(rows))
	for _, row := range rows {
		if strings.Contains(strings.ToLower(row.Ref.Name), query) || strings.Contains(strings.ToLower(row.Ref.BundleID), query) {
			filtered = append(filtered, row)
		}
	}
	return filtered
}

func buildAppEnhancementBrowsersDialog(translator *i18n.Translator, input appEnhancementViewStateInput) appEnhancementBrowsersDialog {
	state := appEnhancementBrowsersDialog{BundleInput: input.BrowserIDInput, NameInput: input.BrowserNameInput}
	installed, paths := map[string]bool{}, map[string]string{}
	for _, app := range input.Apps {
		key := strings.ToLower(appctx.BrowserKey(app.BundleID, app.Name, app.Path)) // Windows: chrome for chrome.exe
		installed[key] = true
		if _, ok := paths[key]; !ok {
			paths[key] = app.Path
		}
	}
	var others []string
	for _, browser := range appctx.Browsers(input.CustomBrowsers) {
		if len(input.Apps) > 0 && !installed[strings.ToLower(browser.BundleID)] && appctx.IsBuiltin(browser.BundleID) {
			others = append(others, browser.Name)
			continue
		}
		statusText, statusTone := appEnhancementBrowserStatus(translator, browser, input.URLReads)
		state.Rows = append(state.Rows, appEnhancementBrowserRow{
			Ref:    appEnhancementIconRef{BundleID: browser.BundleID, Name: browser.Name, Path: cmp.Or(appEnhancementPath(input.Apps, browser.BundleID), paths[strings.ToLower(browser.BundleID)])},
			Custom: !appctx.IsBuiltin(browser.BundleID), Engine: browser.Engine, StatusText: statusText, StatusTone: statusTone,
		})
	}
	if len(others) > 0 {
		state.OthersText = translator.T("Also recognised when installed: %s.", strings.Join(others, translator.T(", ")))
	}
	bundleID := strings.TrimSpace(input.BrowserIDInput)
	state.AddDisabled = bundleID == "" || strings.ContainsAny(bundleID, " /") || appctx.IsBrowser(bundleID, input.CustomBrowsers)
	return state
}

func appEnhancementBrowserStatus(translator *i18n.Translator, browser appctx.Browser, reads map[string]urlRead) (string, string) {
	if read, ok := reads[browser.BundleID]; ok {
		if read.ok {
			return translator.T("Address read"), "success"
		}
		return translator.T("No address: app only"), "warning"
	}
	if browser.Engine == appctx.Gecko || browser.Engine == "" {
		return translator.T("Not tried; may be app only"), "info"
	}
	return translator.T("Not tried yet"), "info"
}

func appEnhancementURLError(translator *i18n.Translator, group appctx.Group, pattern string) string {
	pattern = strings.TrimSpace(pattern)
	if pattern == "" {
		return ""
	}
	if err := appctx.CheckPattern(pattern); err != nil {
		return uitext.PatternErrorTextFor(translator, err)
	}
	if slices.ContainsFunc(group.URLs, func(existing string) bool {
		return appctx.CanonicalPattern(existing) == appctx.CanonicalPattern(pattern)
	}) {
		return translator.T("This rule already has it")
	}
	return ""
}

func appEnhancementCustomAutoKeyError(translator *i18n.Translator, keys string) string {
	if _, err := appctx.ParseAutoKey(keys); err != nil || strings.TrimSpace(keys) == "" {
		return i18n.PlatformFor(translator, "Enter one key, with or without modifiers: Return, Command+Return, Tab.", "Enter one key, with or without modifiers: Enter, Ctrl+Enter, Tab.")
	}
	return ""
}

func appEnhancementPatternErrorCode(err error) string {
	switch err {
	case appctx.ErrPatternEmpty:
		return "empty"
	case appctx.ErrPatternSpace:
		return "space"
	case appctx.ErrPatternScheme:
		return "scheme"
	default:
		return "host"
	}
}

func appEnhancementPath(apps []proto.AppInfo, bundleID string) string {
	for _, app := range apps {
		if strings.EqualFold(app.BundleID, bundleID) {
			return app.Path
		}
	}
	return ""
}

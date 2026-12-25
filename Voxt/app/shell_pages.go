package main

// The sidebar's pages (shell.go): their groups, paths, titles, icons and
// badges, the ⌘1–⌘6 shortcuts and the paths that moved.

import (
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// navPage is a page of the sidebar.
type navPage struct {
	path, title string // title: English, translated where shown (pageTitle)
	icon        icons.Icon
}

// navGroup is a section of the sidebar; the first has no title.
type navGroup struct {
	id    string // English title, translated by groupTitleFor; "" for none
	pages []navPage
}

// navGroups are the sidebar's sections and pages, in order.
// pages.go keeps the pages' views; their icons are below.
var navGroups = []navGroup{
	{"", []navPage{
		{"/home", "Home", homeIcon},
	}},
	{"Saved", []navPage{
		{"/history", "History", historyIcon},
		{"/notes", "Notes", notesIcon},
		{"/meetings", "Meetings", meetingIcon},
	}},
	{"Assistants", []navPage{
		{tasksPath, "Tasks", tasksIcon},
		{sglivePath, "SGLive", sgliveIcon},
	}},
	{"Resources", []navPage{
		{"/dictionary", "Dictionary", dictionaryIcon},
		{"/snippets", "Snippets", snippetsIcon},
	}},
	{"System", []navPage{ // not in the sidebar: Lab's, About's and the footer's
		{"/app-enhancement", "App rules", appEnhancementIcon},
		{"/logs", "Logs", logsIcon},
		{settingsPath, "Settings", settingsIcon}, // the dialog over the page, not a page of the router
	}},
}

// labPages are Lab's: how it works, the features with instructions, and
// what is not settled yet.
var labPages = []navPage{
	{"/lab", "Lab", icons.LineFlask},
	{"/lab-transcribe", "Transcribe", transcribeIcon},
	{"/lab-translate", "Translate", translateIcon},
	{"/lab-rewrite", "Ask", rewriteIcon},
	{"/lab-meetings", "Meetings", meetingIcon},
	{labTasksPath, "Tasks", tasksIcon},
	{labExperimentsPath, "Experiments", icons.LineSliders},
}

// labExperimentsPath is Lab's page of the settings that are not settled yet.
const labExperimentsPath = "/lab-experiments"

// labTasksPath is Tasks' page in Lab, there while Tasks is on.
const labTasksPath = "/lab-tasks"

// labFeaturePages are the pages of labPages with a feature's instructions.
var labFeaturePages = labPages[1 : len(labPages)-1]

func inLab(path string) bool {
	return path == "/lab" || strings.HasPrefix(path, "/lab-") || path == "/app-enhancement"
}

// settingsPath opens the settings dialog (navigate), at the section shown
// last.
const settingsPath = "/settings"

// shortcutPages are the pages ⌘1…⌘6 open, in that order.
var shortcutPages = []string{"/home", "/history", "/notes", "/meetings", "/dictionary", "/lab"}

// pageHidden reports whether path is the page of a feature the user hid
// (settings.Features.Hidden, whose ids are the pages' paths).
func (a *app) pageHidden(path string) bool { return pageHiddenIn(a.prefs.Features, path) }

func pageHiddenIn(features settings.Features, path string) bool {
	if path == sglivePath { // its section of the settings shows also while it is off
		return !features.SGLive.On || !sgliveShipped()
	}
	return features.IsHidden(strings.TrimPrefix(path, "/"))
}

// pages are every page of the sidebar, in its order: the router's pages,
// so not Settings, whose item opens its dialog.
var pages = func() []navPage {
	var out []navPage
	for _, g := range navGroups {
		for _, p := range g.pages {
			if p.path != settingsPath {
				out = append(out, p)
			}
		}
	}
	return out
}()

// topLevel reports whether path is a page the sidebar goes to, which has no way back in its top bar.
func topLevel(path string) bool {
	return inLab(path) || path != "/logs" && slices.ContainsFunc(pages, func(p navPage) bool { return p.path == path })
}

// meetingPath is the page of a meeting, and meetingOf the meeting of a page, "" for the others.
func meetingPath(id string) string { return "/meetings/" + id }

func meetingOf(path string) string {
	id, ok := strings.CutPrefix(path, "/meetings/")
	if !ok {
		return ""
	}
	return id
}

// pageKeys is the shortcut of a page ("⌘1"), "" when it has none.
func pageKeys(path string) string {
	for i, p := range shortcutPages {
		if p == path {
			return "⌘" + itoa(i+1)
		}
	}
	return ""
}

func groupTitleFor(translator *i18n.Translator, id string) string {
	switch id {
	case "Saved":
		return translator.T("Saved")
	case "Assistants":
		return translator.T("Assistants")
	case "Resources":
		return translator.T("Yours")
	case "System":
		return translator.T("System")
	}
	return id
}

// Home and History are always reachable. Hiding a link does not hide
// the feature from the command palette, settings or keyboard shortcuts.
func sidebarOptional(path string) bool {
	switch path {
	case "/notes", "/meetings", tasksPath, sglivePath, "/dictionary", "/snippets":
		return true
	}
	return false
}

// navBadge is what a page's sidebar item shows after its title: a count
// or a state, "" for nothing. Areas answer for their pages.
func (a *app) navBadge(path string) string {
	if path == "/dictionary" && len(a.suggestions) > 0 {
		return itoa(len(a.suggestions))
	}
	if path == sglivePath {
		return a.sgliveBadge()
	}
	if n := a.tasksAsking(); path == tasksPath && n > 0 {
		return itoa(n)
	}
	return ""
}

// pageTitle translates a page's title (literal calls, for the key scan).
func pageTitle(path string) string { return pageTitleFor(i18n.CurrentTranslator(), path) }

func pageTitleFor(translator *i18n.Translator, path string) string {
	switch path {
	case "/lab":
		return translator.T("Lab")
	case "/lab-transcribe", "/lab-translate", "/lab-rewrite", "/lab-meetings", labTasksPath:
		return pageTitleFor(translator, strings.Replace(path, "/lab-", "/", 1))
	case labExperimentsPath:
		return translator.T("Experiments")
	case "/home":
		return translator.T("Home")
	case sglivePath:
		return "SGLive"
	case "/history":
		return translator.T("History")
	case "/transcribe":
		return translator.T("Transcribe")
	case "/translate":
		return translator.T("Translate")
	case "/rewrite":
		return translator.X("voice feature", "Ask")
	case "/notes":
		return translator.T("Notes")
	case tasksPath:
		return translator.T("Tasks")
	case "/meetings":
		return translator.T("Meetings")
	case "/app-enhancement":
		return translator.T("App rules")
	case modelsPath:
		return translator.T("Speech models")
	case remotePath:
		return translator.T("Language models")
	case "/dictionary":
		return translator.T("Dictionary")
	case "/snippets":
		return translator.T("Snippets")
	case "/logs":
		return translator.T("Logs")
	case settingsPath:
		return translator.T("Settings")
	}
	return path
}

// movedPaths are pages that moved, and where they are now: links,
// notifications and old settings may still name them.
var movedPaths = map[string]string{
	"/permissions":             "/settings/permissions", // a page of the sidebar until 10-2026
	"/models":                  modelsPath,
	"/models/network":          "/settings/storage",
	"/settings/models/network": "/settings/storage",
	"/settings/notes":          "/settings/shortcuts",
	"/language-models":         remotePath,
	// Pages of the sidebar until 12-2026, now sections of Settings.
	"/transcribe":     "/settings/transcribe",
	"/translate":      "/settings/translate",
	"/rewrite":        "/settings/rewrite",
	tasksSettingsPath: labTasksPath,
	// Overlay style, a settings section until wall 181, is part of Appearance.
	"/settings/overlay": "/settings/appearance",
}

// The pages' and shell's icons: the brand microphone and Solar icons.
var (
	homeIcon           = icons.LineHome
	historyIcon        = icons.LineHistory
	transcribeIcon     = icons.LineMicrophone
	translateIcon      = icons.LineTranslate
	rewriteIcon        = icons.LineAsk // the pen is only for editing text
	appEnhancementIcon = icons.LineApps
	modelsIcon         = icons.LineStar
	remoteIcon         = icons.LineSparkles
	dictionaryIcon     = icons.LineBook
	snippetsIcon       = icons.LineSnippets
	notesIcon          = icons.LineNotes
	tasksIcon          = icons.LineTasks
	meetingIcon        = icons.LinePeople
	sgliveIcon         = icons.LineWaveform
	permissionsIcon    = icons.LineShield
	logsIcon           = icons.ClipboardList
	settingsIcon       = icons.LineGear
	searchIcon         = icons.LineSearch
)

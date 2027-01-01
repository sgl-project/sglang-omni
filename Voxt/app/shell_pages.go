package main

// The sidebar's pages (shell.go): their groups, paths, titles, icons and
// badges, the ⌘1–⌘5 shortcuts and the paths that moved.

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
		{"/history", "History", historyIcon},
	}},
	{"Features", []navPage{
		{"/notes", "Notes", notesIcon},
		{"/transcribe", "Transcribe", transcribeIcon},
		{voiceSearchPath, "Voice Search", searchIcon},
		{"/translate", "Translate", translateIcon},
		{"/rewrite", "Rewrite", rewriteIcon},
		{"/meetings", "Meetings", meetingIcon},
		{tasksPath, "Vocode", tasksIcon},
		{sglivePath, "SGLive", sgliveIcon},
	}},
	{"Resources", []navPage{
		{"/dictionary", "Dictionary", dictionaryIcon},
		{"/snippets", "Snippets", snippetsIcon},
	}},
	{"System", []navPage{ // not in the sidebar: About's and the footer's
		{"/logs", "Logs", logsIcon},
		{settingsPath, "Settings", settingsIcon}, // the dialog over the page, not a page of the router
	}},
}

// Voice Search opens a companion panel over the current page.
const voiceSearchPath = "/" + labSearch

// settingsPath opens the settings dialog (navigate), at the section shown
// last.
const settingsPath = "/settings"

// shortcutPages are the pages ⌘1…⌘5 open, in that order.
var shortcutPages = []string{"/home", "/history", "/notes", "/meetings", "/dictionary"}

// pageHidden reports whether path is the page of a feature the user hid
// (settings.Features.Hidden, whose ids are the pages' paths).
func (a *app) pageHidden(path string) bool { return pageHiddenIn(a.prefs.Features, path) }

func pageHiddenIn(features settings.Features, path string) bool {
	if path == voiceSearchPath {
		return searchPanelPath == ""
	}
	if path == sglivePath { // its section of the settings shows also while it is off
		return !features.SGLive.On || !sgliveShipped()
	}
	return features.IsHidden(strings.TrimPrefix(path, "/"))
}

func sidebarOptional(path string) bool {
	switch path {
	case voiceSearchPath:
		return searchPanelPath != ""
	case "/notes", "/transcribe", "/translate", "/rewrite", "/meetings", tasksPath, sglivePath, "/dictionary", "/snippets":
		return true
	}
	return false
}

// Settings and its section links open over the page, not as a router page.
var pages = func() []navPage {
	var out []navPage
	for _, g := range navGroups {
		for _, p := range g.pages {
			if p.path != settingsPath && p.path != voiceSearchPath && movedPaths[p.path] == "" {
				out = append(out, p)
			}
		}
	}
	return out
}()

// topLevel reports whether path is a page the sidebar goes to, which has no way back in its top bar.
func topLevel(path string) bool {
	return path != "/logs" && slices.ContainsFunc(pages, func(p navPage) bool { return p.path == path })
}

// featurePageSection is the Settings section whose content belongs to a
// feature's ordinary top-level page. Old /settings/... links are aliases.
func featurePageSection(path string) (string, bool) {
	switch path {
	case "/transcribe":
		return "transcribe", true
	case "/translate":
		return "translate", true
	case "/rewrite":
		return "rewrite", true
	}
	return "", false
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
	case "Features":
		return translator.T("Features")
	case "Resources":
		return translator.T("Across features")
	case "System":
		return translator.T("System")
	}
	return id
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
	case "/home":
		return translator.T("Home")
	case sglivePath:
		return "SGLive"
	case "/history":
		return translator.T("History")
	case "/transcribe":
		return translator.T("Transcribe")
	case voiceSearchPath:
		return translator.T("Voice Search")
	case "/translate":
		return translator.T("Translate")
	case "/rewrite":
		return translator.T("Rewrite")
	case "/notes":
		return translator.T("Notes")
	case tasksPath:
		return translator.T("Vocode")
	case "/meetings":
		return translator.T("Meetings")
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
	// Feature Settings links resolve to the one top-level page per feature.
	"/settings/transcribe": "/transcribe",
	"/settings/translate":  "/translate",
	"/settings/rewrite":    "/rewrite",
	// Lab and its pages, sections of Settings since 12-2026.
	"/lab":             "/settings/how-it-works",
	"/lab-transcribe":  "/transcribe",
	"/lab-translate":   "/translate",
	"/lab-rewrite":     "/rewrite",
	"/lab-meetings":    "/settings/meetings",
	"/lab-tasks":       tasksSettingsPath,
	"/lab-experiments": "/settings/experiments",
	"/app-enhancement": appRulesPath,
	// Overlay style, a settings section until wall 181, is part of Appearance.
	"/settings/overlay": "/settings/appearance",
}

// The pages' and shell's icons: the brand microphone and Solar icons.
var (
	homeIcon           = icons.Home2
	historyIcon        = icons.History
	transcribeIcon     = icons.VoxtMicrophone
	translateIcon      = icons.Global
	rewriteIcon        = icons.PenNewRound
	appEnhancementIcon = icons.Target
	modelsIcon         = icons.Widget2
	remoteIcon         = icons.Cloud
	dictionaryIcon     = icons.NotebookBookmark
	snippetsIcon       = icons.TextSquare
	notesIcon          = icons.Notes
	tasksIcon          = icons.Command
	meetingIcon        = icons.Dialog
	sgliveIcon         = icons.Soundwave
	permissionsIcon    = icons.ShieldKeyhole
	logsIcon           = icons.ClipboardList
	settingsIcon       = icons.Settings
	searchIcon         = icons.Magnifer
)

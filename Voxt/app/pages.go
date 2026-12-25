package main

// The pages of the sidebar: Home (home_page.go), History
// (history_page.go), App enhancement (appenhance_page.go), Dictionary
// (dictionary_page.go) and Logs (shell_logs.go). Permissions and the
// model resources are sections of the settings dialog.

import (
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// pages builds the page the router shows.
func (a *app) pages(c *uiContext) {
	defer func() { pageScrolls.at = nil }()
	a.router.View(c, func(r *uiRoute) {
		pageScrolls.path, pageScrolls.at = r.Path(), a.scrolls
		for _, p := range labPages {
			if r.Match(p.path) {
				r.Title(pageTitle(p.path))
				a.labPage(c, p.path)
				return
			}
		}
		for _, p := range pages {
			if r.Match(p.path) {
				r.Title(pageTitle(p.path))
				a.page(c, p)
				return
			}
		}
		if r.Match(meetingPath("{id}")) {
			r.Title(a.pageName(r.Path()))
			a.page(c, navPage{path: "/meetings"})
			return
		}
		if r.Match(llmDebugPath) {
			r.Title(i18n.T("Language model debug"))
			model := a.llmDebugModel()
			llmDebugView(c, &model, a, &a.llmDbg.llmDebugUI)
			return
		}
		r.Title(i18n.T("Not found"))
		notFoundPage(c, r.Path(), a)
	}).Grow(1).MinHeight(0)
}

// pageShown runs when the router goes to path: pages that read something
// when they show start it here.
func (a *app) pageShown(path string) {
	a.pageAt = path
	if section(path) != "/meetings" {
		a.stopMeetingAudioWatch(a.mv.detail)
	}
	if path != tasksPath {
		a.tasksLeft() // tasks_firstrun.go
	}
	if id := meetingOf(path); id != "" && (a.mv.detail == nil || a.mv.detail.id != id) {
		a.showMeetingDetail(id)
	}
	switch path {
	case "/home":
		a.loadHome() // home_controller.go
	case "/history":
		a.historyShown() // history_page.go
	case "/lab", "/lab-transcribe", "/lab-translate", "/lab-rewrite", "/lab-meetings":
		a.loadGlossaryTerms() // its count, and the prompt's preview
	case "/app-enhancement":
		a.aeShown() // appenhance_page.go
	case "/dictionary":
		a.dictShown() // dictionary_page.go
	case "/snippets":
		a.loadSnippets() // snippets_controller.go
	case "/notes":
		a.loadNotes() // notes_page.go
	case tasksPath:
		a.tasksShown() // tasks_runtime.go
	case sglivePath:
		a.leaveSGLivePage() // sglive_page_controller.go
	case "/meetings":
		a.dropMeetingDetail()
		a.loadMeetings() // meetings_page.go
	}
}

// page builds one page of the sidebar.
func (a *app) page(c *uiContext, p navPage) {
	switch p.path {
	case "/home":
		a.prepareHomePage()
		model := a.homePageModel(time.Now())
		homePage(c, &model, a)
		a.shareDialog(c)    // share_controller.go
		a.insightsDialog(c) // insights_controller.go
		return
	case "/logs":
		logsPage(c, a.logsModel(), a, a.logsLocal())
		return
	case "/history":
		a.prepareHistoryPage()
		model := a.historyPageModel(time.Now())
		historyPage(c, &model, a, &a.histUI, a.pageWidth(c))
		historyDeleteDialog(c, &a.histUI, a)
		a.prepareHistorySettings()
		if a.histSetUI.open {
			settingsModel := a.historySettingsModel()
			historySettingsDialog(c, &settingsModel, a, &a.histSetUI)
		}
		return
	case "/app-enhancement":
		model := a.appEnhancementModel()
		appEnhancementPage(c, &model, a, &a.aeUI, a.pageWidth(c), a)
		a.flushIcons()
		return
	case "/dictionary":
		a.prepareDictionaryPage()
		model := a.dictionaryPageModel()
		dictionaryPage(c, &model, a, &a.dictUI)
		return
	case "/snippets":
		model := a.snippetsPageModel()
		snippetsPage(c, &model, a, &a.snipUI)
		return
	case "/meetings":
		a.prepareMeetingsPage()
		model := a.meetingsPageModel(time.Now())
		model.KeyNotice = a.keyNotice(hotkey.Meeting)
		meetingsPage(c, &model, a, &a.mvUI)
		meetingDeleteDialog(c, &a.mvUI, a)
		meetingContextSheet(c, &model, a, &a.mvUI.context)
		return
	case "/notes":
		a.prepareNotesPage()
		model := a.notesPageModel(time.Now())
		notesPage(c, &model, a, &a.nvUI)
		return
	case sglivePath:
		model := a.sglivePageModel()
		sglivePage(c, &model, a)
		return
	case tasksPath:
		model := a.tasksPageModel(time.Now())
		model.KeyNotice = a.keyNotice(hotkey.Task)
		tasksPage(c, &model, a, &a.tasksUI)
		return
	}
	topBar(c, pageTitle(p.path), "", nil)
	emptyState(c, p.icon, pageTitle(p.path), "", nil)
}

func (a *app) labPage(c *uiContext, path string) {
	switch path {
	case "/lab":
		labOverview(c, a.labModel(), a, &a.lab.ui)
	case "/lab-meetings":
		part := labMeetingPart(&a.lab.ui)
		labMeetings(c, a.meetingSettingsModel(), a.labModel(), a, &a.lab.ui, a.labTestModel(part), &a.labTestFor(part).llmDebugUI)
	case labTasksPath:
		labTasksPage(c, a.tasksSettingsModel(), a.labModel(), a, &a.lab.ui, &a.settingsForm.settingsTasksLocalUI)
	case labExperimentsPath:
		labExperiments(c, a.experimentalSettingsModel(), a, &a.settingsForm)
	default:
		feature := path[len("/lab-"):]
		state := a.featurePageModel(feature)
		state.KeyNotice = a.keyNotice(feature)
		labFeature(c, &state, a.labModel(), labFeatureActions{featurePackDownloads{a}, a}, a.fui(feature), &a.lab.ui, a.labTestModel(feature), &a.labTestFor(feature).llmDebugUI)
	}
	labTextSheet(c, a.labSheetModel(), &a.lab.ui.sheet, a.saveLabText, a.restoreLabText)
}

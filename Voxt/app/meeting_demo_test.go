package main

import (
	"cmp"
	"image/png"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

func newMeetingDemoTester(t *testing.T, host *meetingDemoHost) *ui.Tester {
	t.Helper()
	fixture := host.current()
	width, height := 1000, 700+60*strings.Count(fixture.name, "/detail-") // a meeting's page: its transcript's second line, under Linux fonts
	if fixture.state.Kind == "remote-dialog" {
		height = 1600
	}
	if fixture.state.Kind == "feature" {
		height = 2400
	}

	if fixture.state.Kind == "overlay" && fixture.state.Overlay.Visible {
		model := meetingOverlayLayoutModel(*fixture.state.Overlay, meetingMenuNone, false, 0)
		width, height = model.Width, model.Height+48+meetingMenuMaxH // room for a menu, which grows the app's window
	}
	if fixture.state.Kind == "session-overlay" && host.sessionState.Mode != ovHidden {
		placement := host.sessionDemoPlacement()
		width, height = max(width, placement.width), placement.height+48
	}
	if fixture.state.Kind == "appenhance" {
		height = 1400

	}
	tester := ui.NewTester(func(c *ui.Context) { meetingDemoView(c, host) }, width, height)
	tester.SetLocale(fixture.locale)
	tester.SetFontSmoothing(hudSmoothing)
	frames(tester)
	return tester
}

func selectMeetingDemoFixture(t *testing.T, host *meetingDemoHost, name string) {
	t.Helper()
	for index, fixture := range host.fixtures {
		if fixture.name == name {
			host.selectMeetingFixture(index - host.selected)
			return
		}
	}
	t.Fatalf("no fixture %s", name)
}

func TestMeetingDemoScreenshots(t *testing.T) {
	host, err := loadMeetingDemoHost("testdata/meeting")
	if err != nil {
		t.Fatal(err)
	}
	output := os.Getenv("VOXTNEW_DEMO_SHOTS")
	for index, fixture := range host.fixtures {
		t.Run(fixture.name, func(t *testing.T) {
			host.selectMeetingFixture(index - host.selected)
			tester := newMeetingDemoTester(t, host)
			if rules := host.current().state.AppEnhancement; rules != nil {
				host.appEnhancementUI.editing = rules.Enabled && rules.Detail != nil && rules.Browsers == nil && rules.Delete == nil && rules.Error == ""
			}
			if host.current().state.Settings != nil {
				form := &host.settingsForm
				form.orderOpen = true
			}
			frames(tester)
			want, _, _ := strings.Cut(meetingDemoSentinel(fixture), "\n\n") // a long result's paragraphs are apart
			if !tester.HasText(want) {                                      // the try is on the feature's page of Lab
				host.feature.lab = true
				frames(tester)
			}
			waitLoadingLine(tester, want)
			if want != "" && !tester.HasText(want) {
				t.Fatalf("fixture does not show %q; texts %q", want, tester.Texts())
			}
			image := tester.Image()
			if image.Bounds().Empty() || len(image.Pix) == 0 {
				t.Fatal("empty frame")
			}
			if output == "" {
				return
			}
			if err := os.MkdirAll(output, 0o755); err != nil {
				t.Fatal(err)
			}
			path := filepath.Join(output, strings.ReplaceAll(fixture.name, "/", "-")+".png")
			file, err := os.Create(path)
			if err != nil {
				t.Fatal(err)
			}
			encodeErr := png.Encode(file, image)
			closeErr := file.Close()
			if encodeErr != nil {
				t.Fatal(encodeErr)
			}
			if closeErr != nil {
				t.Fatal(closeErr)
			}
		})
	}
}

func meetingDemoSentinel(fixture meetingDemoFixture) string {
	state := fixture.state
	switch state.Kind {
	case "start":
		return state.Start.Text
	case "overlay":
		switch overlay := state.Overlay; {
		case !overlay.Visible:
			return fixture.name
		case overlay.Question != nil:
			return overlay.Question.Title
		case overlay.Saved:
			return i18n.T("Saved to Meetings")
		case overlay.Note != "":
			return overlay.Note
		case overlay.Problem != nil && (overlay.Collapsed || overlay.Shape == meetingShapeMemo):
			return overlay.Problem.Short
		case overlay.Problem != nil:
			return overlay.Problem.Text
		case len(overlay.Rows) > 0 && !overlay.Collapsed && overlay.Shape != meetingShapeMemo: // Voice memo shows them under the pointer
			return overlay.Rows[len(overlay.Rows)-1].Text
		}
		return state.Overlay.ElapsedText
	case "page":
		page := state.Page
		if page.Detail != nil {
			if page.Detail.Loading {
				return i18n.T("Loading…")
			}
			if page.Detail.Error != "" {
				return page.Detail.Error
			}
			return page.Detail.Title
		}
		if page.Error != "" {
			return page.Error
		}
		if page.Query != "" && page.MeetingCount == 0 {
			return i18n.T("Nothing matches “%s”", page.Query)
		}
		if page.Read && page.MeetingCount == 0 && page.Query == "" {
			return i18n.T("No meetings yet")
		}
		return i18n.T("Meetings")
	case "history":
		history := state.History
		if history.Detail != nil {
			return i18n.T("Entry details")
		}
		if history.Error != "" {
			return history.Error
		}
		if history.Empty != nil {
			return history.Empty.Title
		}
		if history.FolderNotice != "" {
			return history.FolderNotice
		}
		for _, row := range history.Rows {
			if row.Retry.Active {
				return row.Meta
			}
		}
		return i18n.T("History")
	case "history-settings":
		settings := state.HistorySettings
		if settings.DeleteAudioAsk {
			return i18n.T("Delete every recording?")
		}
		if settings.Busy {
			return settings.BusyLabel
		}
		if settings.MissingNotice != "" {
			return settings.MissingNotice
		}
		return i18n.T("History settings")
	case "session-overlay":
		if state.Session.Mode == ovHidden {
			return fixture.name
		}
		return sessionOverlayContentSentinel(*state.Session)
	case "onboarding":
		if !state.Onboarding.Open {
			return fixture.name
		}
		return state.Onboarding.Title
	case "feature":
		feature := state.Feature
		return feature.Title
	case "history-access":
		access := state.HistoryAccess
		if access.Ask {
			return i18n.Platform("Let programs on this Mac read the history?", "Let programs on this PC read the history?")
		}
		if access.LastRead != "" {
			return access.LastRead
		}
		return i18n.T("Other programs")
	case "updates-settings":
		settings := state.UpdatesSettings
		if !settings.Available {
			return i18n.T("This version does not update automatically.")
		}
		if settings.BundleUpdated {
			return i18n.T("Restart to update")
		}
		if settings.CheckDescription != "" {
			return settings.CheckDescription
		}
		return i18n.T("Check now")
	case "updates-release":
		return state.UpdatesRelease.Title
	case "home":
		home := state.Home
		if !home.KeepHistory {
			return i18n.T("History is off, so nothing shows here")
		}
		return i18n.T("Home")
	case "appenhance":
		enhancement := state.AppEnhancement
		if enhancement.Apps != nil {
			if enhancement.Apps.Loading {
				return i18n.T("Looking for apps…")
			}
			if enhancement.Apps.Error != "" {
				return enhancement.Apps.Error
			}
			if enhancement.Apps.NoMatches {
				return i18n.T("No app matches.")
			}
			return enhancement.Apps.Title
		}
		if enhancement.Browsers != nil {
			return i18n.T("Voxt reads the current tab's address when you press a shortcut.")
		}
		if enhancement.Delete != nil {
			return enhancement.Delete.Title
		}
		if enhancement.Error != "" {
			return enhancement.Error
		}
		if !enhancement.Enabled {
			return i18n.T("App rules are off")
		}
		if enhancement.Detail != nil {
			if enhancement.Detail.AutoKey.Error != "" {
				return enhancement.Detail.AutoKey.Error
			}
			if enhancement.Detail.URLError != "" {
				return enhancement.Detail.URLError
			}
			for _, row := range enhancement.Detail.URLs {
				if row.Warning != "" {
					return row.Warning
				}
				if row.Canonical != "" {
					return row.Canonical
				}
			}
		}
		return i18n.T("App rules")

	case "dictionary":
		dictionary := state.Dictionary
		if dictionary.ScanOpen {
			if dictionary.Scan.Body != "" {
				return dictionary.Scan.Body
			}
			if dictionary.Scan.Warning != "" {
				return dictionary.Scan.Warning
			}
			return i18n.T("Scan history")
		}
		if dictionary.Edit.Open {
			if dictionary.Edit.Error != "" {
				return dictionary.Edit.Error
			}
			if dictionary.Edit.ID != "" {
				return i18n.T("Edit word")
			}
			return i18n.T("Add a word")
		}
		if dictionary.Tab == dictNotesTab {
			return i18n.T("Personal dictionary")
		}
		if dictionary.Error != "" {
			return dictionary.Error
		}
		if len(dictionary.Terms) == 0 && dictionary.ListFor != "" {
			return i18n.T("No word matches “%s”", dictionary.ListFor)
		}
		if len(dictionary.Terms) == 0 {
			return i18n.T("Dictionary")
		}
		return dictionary.Terms[0].Term
	case "notes":
		notes := state.Notes
		if len(notes.Shortcut.Problems) > 0 {
			return notes.Shortcut.Problems[0]
		}
		if notes.Error != "" {
			return notes.Error
		}
		if !notes.Read {
			return i18n.T("Notes")
		}
		if len(notes.Rows) == 0 {
			return i18n.T("Notes")
		}
		return notes.Rows[0].Text
	case "remote":
		remote := state.Remote
		if remote.BackBar != nil {
			return remote.BackBar.Text
		}
		for _, group := range remote.Cards.Groups {
			for _, card := range group.Cards {
				if card.Test != nil && card.Test.State == "failure" {
					return card.Test.Text
				}
				if card.Missing != "" {
					return card.StatusText
				}
				if card.KeyStatus == remoteStatusWarning {
					return card.KeyText
				}
				if card.Name != "" {
					return card.Name
				}
			}
		}
		return i18n.T("AI services")
	case "remote-cards":
		for _, group := range state.RemoteCards.Groups {
			for _, card := range group.Cards {
				if card.Test != nil && card.Test.State == "failure" {
					return card.Test.Text
				}
				if card.Realtime {
					return i18n.T("Realtime")
				}
				if card.Name != "" {
					return card.Name
				}
			}
		}
		return fixture.name
	case "remote-dialog":
		dialog := state.RemoteDialog
		if dialog.ChatGPT != nil {
			if dialog.ChatGPT.Error != "" {
				return dialog.ChatGPT.Error
			}
			if dialog.ChatGPT.Running {
				return i18n.T("Waiting for the browser…")
			}
			if dialog.ChatGPT.Email != "" {
				return dialog.ChatGPT.Email
			}
		}
		if dialog.Error != "" {
			return dialog.Error
		}
		if dialog.Test.LongText != "" {
			return dialog.Test.LongText
		}
		if dialog.Key != nil && dialog.Key.Warning != "" {
			return dialog.Key.Warning
		}
		return dialog.Subtitle
	case "remote-debug":
		debug := state.RemoteDebug
		if !debug.Ready {
			return i18n.T("Set up a language model first.")
		}
		if debug.Running {
			return i18n.T("Waiting for the answer…")
		}
		if debug.Result != nil {
			if debug.Result.Error != "" {
				return debug.Result.Error
			}
			return debug.Result.Answer
		}
		return debug.Form.Prompt
	case "models":
		models := state.Models
		if models.Network.Open {
			return i18n.T("Custom proxy")
		}
		if models.Delete.Plain != nil {
			return models.Delete.Plain.Prompt
		}
		if models.Delete.Shared != nil {
			if models.Delete.Shared.ForAll {
				return models.Delete.Shared.AllPrompt
			}
			return models.Delete.Shared.RemovePrompt
		}
		for _, card := range append(append(append([]modelCardViewState{}, models.ASR...), models.LLM...), models.Hidden...) {
			for _, row := range card.Rows {
				if row.Error != nil {
					return row.Error.Message
				}
				if row.Progress != nil {
					return row.Progress.Label
				}
				return row.Name
			}
		}
		return i18n.T("Speech models")

	case "settings":
		return settingsDemoExpectedText(state.Settings)
	case "meeting-settings":
		return i18n.T("Tell speakers apart")
	case "shortcut-prompt":
		return state.ShortcutPrompt.OtherApp
	case "key-recorder":
		return state.KeyRecorder.Text
	case "shell":
		return shellDemoSentinel(state)
	case "shell-nav":
		if len(state.Nav.Groups) > 0 && len(state.Nav.Groups[0].Pages) > 0 {
			return state.Nav.Groups[0].Pages[0].Title
		}
		return fixture.name
	case "shell-notices":
		return state.Notices[0].Title
	case "shell-logs":
		if len(state.Logs.Lines) == 0 {
			if state.Logs.Query != "" {
				return i18n.T("Nothing matches “%s”", state.Logs.Query)
			}
			return i18n.T("No log lines yet.")
		}
		return state.Logs.Lines[0].Message
	case "shell-palette":
		if len(state.Palette.Items) == 0 {
			return i18n.T("No matching commands")
		}
		return state.Palette.Items[0].Title
	case "shell-sheet":
		return i18n.T("Keyboard shortcuts")
	case "shell-announcement":
		return state.Announcement.Title
	default:
		return cmp.Or(snippetsDemoSentinel(state), sglivePageDemoSentinel(state), voicePrimitivesSentinel(state))
	}
}

// shellDemoSentinel is the text a shell fixture must show.
func shellDemoSentinel(state meetingFixtureState) string {
	shell := state.Shell
	if state.ShellUI != nil {
		if state.ShellUI.AnnouncementOpen && state.Announcement != nil {
			return state.Announcement.Title
		}
		if state.ShellUI.SheetOpen {
			return i18n.T("Keyboard shortcuts")
		}
		if state.ShellUI.PaletteOpen && shell.Palette != nil && len(shell.Palette.Items) > 0 {
			return shell.Palette.Items[0].Title
		}
	}
	if shell.Nav != nil && shell.Nav.RailChosen && shell.Nav.Rail {
		// The rail keeps the cards in the Settings icon's popover.
		return i18n.T("Settings")
	}
	if len(shell.Notices) > 0 {
		return shell.Notices[0].Title
	}
	return i18n.T("Home")
}

func TestMeetingDemoSwitchesFixtures(t *testing.T) {
	previousLocale := i18n.Locale()
	t.Cleanup(func() { i18n.SetLocale(previousLocale) })
	host, err := loadMeetingDemoHost("testdata/meeting")
	if err != nil {
		t.Fatal(err)
	}
	initial := host.selected
	host.pageUI.query = "stale"
	host.pageUI.detail = &meetingDetailLocalUI{question: "stale"}
	host.overlayUI.menu = meetingMenuMore
	host.historyUI.query, host.historyUI.sel = "stale", "stale"
	host.historySettingsUI.exportSel = "stale"
	host.historyAccessUI.ask = true
	host.updatesUI.relOpen, host.updatesUI.autoInstall = true, true
	host.historyUI.delAsk, host.historyUI.delID = true, "stale"
	host.onboardingUI.open = !host.onboardingUI.open
	host.appEnhancementUI.sel = "stale"
	host.appEnhancementUI.appsQuery = "stale"

	host.dictionaryUI.query = "stale"
	host.dictionaryUI.editOpen = true
	host.dictionaryUI.scanOpen = true
	host.dictionaryUI.notes.text = "stale"
	host.remoteDialogUI.endpoint = "stale"
	host.remoteDebugUI.prompt = "stale"
	host.modelsUI.netOpen = true
	host.modelsUI.modelShared = &sharedDelete{id: "stale"}
	host.feature.local.lang = "stale"
	host.settingsForm.search = "stale"
	host.settingsForm.findN = 3
	host.settingsForm.clearHistoryAsk = true
	host.settingsForm.ovStyle.margin = 42
	host.settingsStorageUI.resetAsk, host.settingsStorageUI.resetText = "everything", "stale"
	host.updatesUI.autoCheck = true
	host.settingsMeetingUI.hide = true
	host.settingsOpen = true
	host.settingsRouter.Replace("/about")
	tester := newMeetingDemoTester(t, host)
	if err := tester.ClickControl("Continue"); err != nil {
		t.Fatal(err)
	}
	frames(tester)
	if host.selected != (initial+1)%len(host.fixtures) {
		t.Fatalf("selected %d, want %d", host.selected, initial+1)
	}
	if want := meetingDemoSentinel(host.current()); want != "" && !tester.HasText(want) {
		t.Fatalf("next fixture does not show %q", want)
	}
	if host.pageUI.query != "" || host.overlayUI.menu != meetingMenuNone || host.pageUI.detail != nil && host.pageUI.detail.question != "" ||
		host.historyUI.query != "" || host.historyUI.sel != "" || host.historySettingsUI.exportSel != "" || host.historyAccessUI.ask ||
		host.updatesUI.relOpen || host.updatesUI.autoInstall ||
		host.historyUI.delAsk || host.historyUI.delID != "" ||
		host.appEnhancementUI.appsQuery != "" || host.appEnhancementUI.sel == "stale" ||
		host.dictionaryUI.query != "" || host.dictionaryUI.editOpen || host.dictionaryUI.scanOpen || host.dictionaryUI.notes.text != "" ||
		host.remoteDialogUI.endpoint == "stale" || host.remoteDebugUI.prompt == "stale" ||
		host.modelsUI.netOpen || host.modelsUI.modelShared != nil ||
		host.feature.local.lang == "stale" {
		t.Fatal("fixture switch kept local UI state")
	}
	if state := host.current().state.Onboarding; state != nil && host.onboardingUI.open != state.Open {
		t.Fatal("fixture switch kept the onboarding dialog state")
	}
	if !reflect.DeepEqual(host.settingsForm, settingsForm{}) {
		t.Fatalf("fixture switch kept settings form state: %+v", host.settingsForm)
	}
	if host.settingsStorageUI != (settingsStorageLocalUI{}) ||
		host.updatesUI.autoCheck || host.updatesUI.autoInstall || host.updatesUI.beta ||
		host.settingsMeetingUI != (meetingSettingsUI{}) || host.settingsOpen {
		t.Fatal("fixture switch kept settings dialog state")
	}
	if host.settingsRouter.Path() != "/general" {
		t.Fatal("fixture switch kept settings router")
	}
	if host.settingsDialogUI.Open != &host.settingsOpen || host.settingsDialogUI.Router != host.settingsRouter ||
		host.settingsDialogUI.Form != &host.settingsForm || host.settingsDialogUI.HistoryAccess != &host.historyAccessUI ||
		host.settingsDialogUI.Storage != &host.settingsStorageUI || host.settingsDialogUI.Updates != &host.updatesUI {
		t.Fatal("settings dialog pointers do not address the host's local state")
	}
	if err := tester.ClickControl("Back"); err != nil {
		t.Fatal(err)
	}
	frames(tester)
	if host.selected != initial {
		t.Fatalf("previous selected %d, want %d", host.selected, initial)
	}
	if err := tester.ClickControl("Back"); err != nil {
		t.Fatal(err)
	}
	frames(tester)
	want := (initial - 1 + len(host.fixtures)) % len(host.fixtures)
	if host.selected != want {
		t.Fatalf("wrapped selected %d, want %d", host.selected, want)
	}
	if i18n.Locale() != host.current().locale {
		t.Fatalf("locale %q, fixture locale %q", i18n.Locale(), host.current().locale)
	}
	if len(host.calls) != 0 {
		t.Fatalf("selector called domain actions: %v", host.calls)
	}
}

func TestMeetingDemoRejectsUnknownFields(t *testing.T) {
	directory := t.TempDir()
	if err := os.Mkdir(filepath.Join(directory, "en"), 0o755); err != nil {
		t.Fatal(err)
	}
	data := []byte(`{"name":"bad","kind":"page","page":{},"unknown":true}`)
	if err := os.WriteFile(filepath.Join(directory, "en", "bad.json"), data, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := loadMeetingDemoHost(directory); err == nil || !strings.Contains(err.Error(), "unknown") {
		t.Fatalf("load error %v", err)
	}
}

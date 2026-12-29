package main

import (
	"slices"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

type settingsDemoCase struct {
	name     string
	fixture  string
	height   int
	prepare  func(*meetingDemoHost)
	scroll   string
	row      string
	slider   string
	steps    []historyDemoStep
	want     []string
	wantText string
	check    func(*testing.T, *meetingDemoHost)
}

func TestSettingsDemoActionControls(t *testing.T) {
	tests := settingsDemoGeneralCases()
	tests = append(tests, settingsDemoAudioCases()...)
	tests = append(tests, settingsDemoControlCases()...)
	tests = append(tests, settingsDemoKeyRecorderCases()...)
	tests = append(tests, settingsDemoStorageCases()...)
	tests = append(tests, settingsDemoUpdateCases()...)
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			host, err := loadMeetingDemoHost("testdata/meeting")
			if err != nil {
				t.Fatal(err)
			}
			selectMeetingDemoFixture(t, host, test.fixture)
			if test.prepare != nil {
				test.prepare(host)
			}
			tester := newMeetingDemoTester(t, host)
			if test.height > 0 {
				tester.SetSize(1000, test.height)
				frames(tester)
			}
			if test.scroll != "" {
				scrollToText(tester, test.scroll)
				frames(tester)
			}
			if test.row != "" {
				button, buttonOK := tester.Find("Open")
				row, rowOK := tester.Find(test.row)
				if !buttonOK || !rowOK {
					t.Fatalf("cannot locate Open in row %q (texts %q)", test.row, tester.Texts())
				}
				tester.ClickAt(button.X+button.W/2, row.Y+row.H/2)
				frames(tester)
			}
			if test.slider != "" {
				value, ok := tester.Find(test.slider)
				if !ok {
					t.Fatalf("cannot locate slider value %q", test.slider)
				}
				tester.ClickAt(value.X-120, value.Y+value.H/2)
				frames(tester)
			}
			for _, step := range test.steps {
				step.label = platformText(step.label)
				var err error
				switch {
				case step.context:
					err = tester.RightClick(step.label)
				case step.menu:
					err = tester.ChooseMenuItem(step.label)
				case step.text != "":
					err = tester.Click(step.label)
					if err == nil {
						tester.Type(step.text)
					}
				case step.command != "":
					tester.Command(step.command)
				case step.key != 0:
					tester.Key(step.mods, step.key)
				case step.click:
					err = tester.Click(step.label)
				default:
					err = tester.ClickControl(step.label)
				}
				if err != nil {
					t.Fatalf("%s: %v (controls %q)", step.label, err, tester.AccessLabels())
				}
				frames(tester)
			}
			if !slices.Equal(host.calls, test.want) {
				t.Fatalf("calls %q, want %q", host.calls, test.want)
			}
			if test.wantText != "" && !tester.HasText(test.wantText) {
				t.Fatalf("view does not show %q; texts %q", test.wantText, tester.Texts())
			}
			if test.check != nil {
				test.check(t, host)
			}
		})
	}
}

func settingsDemoSearch(query string) func(*meetingDemoHost) {
	return func(host *meetingDemoHost) { host.settingsForm.search = query }
}

func settingsDemoSelect(label string, keys ...ui.Key) []historyDemoStep {
	steps := []historyDemoStep{{label: label}}
	for _, key := range keys {
		steps = append(steps, historyDemoStep{key: key})
	}
	return append(steps, historyDemoStep{key: ui.KeyEnter})
}

func settingsDemoGeneralCases() []settingsDemoCase {
	return []settingsDemoCase{
		{name: "sections", fixture: "en/settings-normal", height: 1400, steps: historySteps("Permissions", "Microphone and sound", "Shortcuts", "Languages", "Appearance", "Privacy", "History and storage", "Models", "Transcribe", "About"), want: []string{
			"navigate /settings/permissions", "navigate /settings/audio",
			"navigate /settings/shortcuts", "navigate /settings/languages", "navigate /settings/appearance", "navigate /settings/privacy", "navigate /settings/storage", "navigate /settings/models", "navigate /settings/transcribe", "navigate /settings/about",
		}},
		{name: "app language", fixture: "en/settings-languages-normal", steps: settingsDemoSelect("Voxt’s language", ui.KeyDown), want: []string{"setAppLanguage en"}},
		{name: "main language", fixture: "en/settings-languages-normal", steps: settingsDemoSelect("You mostly speak", ui.KeyDown), want: []string{"setMainLanguage ja"}},
		{name: "add language", fixture: "en/settings-languages-normal", steps: []historyDemoStep{{label: "You also speak"}, {label: "Add a language"}, {label: "Korean (한국어)", menu: true}}, want: []string{"addOtherLanguage ko"}},
		{name: "remove language", fixture: "en/settings-languages-normal", steps: historySteps("You also speak", "Remove Japanese (日本語)"), want: []string{"removeOtherLanguage ja"}},
		{name: "menu bar only", fixture: "en/settings-normal", steps: historySteps("Menu bar"), want: []string{"setMenuBar true", "setDock false"}},
		{name: "dock only", fixture: "en/settings-normal", steps: historySteps("Dock"), want: []string{"setMenuBar false", "setDock true"}},
		{name: "open at login", fixture: "en/settings-normal", steps: historySteps("Open Voxt at login"), want: []string{"setOpenAtLogin true"}},
		{name: "setup guide", fixture: "en/settings-normal", scroll: "Setup guide", steps: historySteps("Setup guide"), want: []string{"openOnboarding"}},
		{name: "theme", fixture: "en/settings-appearance-normal", steps: historySteps("Dark"), want: []string{"setTheme dark"}},
		{name: "interface scale", fixture: "en/settings-appearance-normal", scroll: "125%", steps: historySteps("125%"), want: []string{"setInterfaceScale 1.25"}},
		{name: "font", fixture: "en/settings-appearance-normal", scroll: "Serif", steps: []historyDemoStep{{label: "Sans"}, {label: "Serif"}}, want: []string{"setFont ", "setFont serif"}},
		{name: "notes off", fixture: "en/settings-appearance-normal", scroll: "Features in the sidebar", steps: historySteps("Show all features", "Show Notes in sidebar"), want: []string{"setSidebarVisible /notes false"}},
		{name: "reduce motion", fixture: "en/settings-appearance-normal", steps: historySteps("Reduce motion"), want: []string{"setReduceMotion true"}},
		{name: "required permissions", fixture: "en/settings-permissions-state-not-determined", steps: historySteps("Ask for the required permissions"), want: []string{"askRequired"}},
		{name: "ask system audio", fixture: "en/settings-permissions-state-not-determined", prepare: settingsDemoSearch("System audio recording"), steps: historySteps("Allow…"), want: []string{"requestPermission systemAudio"}},
		{name: "ask speech recognition", fixture: "en/settings-permissions-state-restricted", prepare: settingsDemoSearch("Speech recognition"), steps: historySteps("Allow…"), want: []string{"requestPermission speechRecognition"}},
		{name: "open microphone permission", fixture: "en/settings-permissions-state-denied", prepare: settingsDemoSearch("Microphone"), steps: historySteps("Open System Settings"), want: []string{"openPrivacy " + privacyMicrophone}},
		{name: "open accessibility permission", fixture: "en/settings-permissions-state-not-determined", prepare: settingsDemoSearch("To type"), steps: historySteps("Open System Settings"), want: []string{"openVoxtPrivacy " + privacyAccessibility}},
		{name: "open system audio permission", fixture: "en/settings-permissions-system-audio-denied", prepare: settingsDemoSearch("System audio recording"), steps: historySteps("Open System Settings"), want: []string{"openPrivacy " + privacyAudioCapture}},
		{name: "open speech permission", fixture: "en/settings-permissions-state-denied", prepare: settingsDemoSearch("Speech recognition"), steps: historySteps("Open System Settings"), want: []string{"openPrivacy " + privacySpeech}},
	}
}

func settingsDemoExpectedText(dialog *settingsDialogViewState) string {
	switch {
	case dialog.Meeting != nil:
		return i18n.T("Tell speakers apart")
	case dialog.Audio != nil:
		audio := dialog.Audio
		if audio.DevicesError != "" {
			return audio.DevicesError
		}
		if !audio.HelperReady {
			return i18n.T("Voxt can’t see your microphones")
		}
		for _, pair := range audio.Sounds.Pairs {
			if pair.Playing {
				return pair.PlayLabel
			}
		}
		if audio.Sounds.SourceID == soundSystemID {
			return i18n.T("Start and stop sounds")
		}
		if audio.DevicesLoading || audio.Sounds.SourceID == soundNoneID {
			return i18n.T("Microphone")
		}
		if len(audio.Devices) > 0 {
			return audio.Devices[0].Name
		}
		if audio.DevicesRead {
			return i18n.T("No other microphone is connected.")
		}
		return i18n.T("No microphone chosen, so Voxt records from the system's default input.")
	case dialog.General != nil:
		if dialog.Path != "/languages" {
			return i18n.T("Show Voxt in")
		}
		if len(dialog.General.OtherLanguages) == 0 {
			return i18n.T("You also speak")
		}
		return dialog.General.OtherLanguages[0].Label
	case dialog.Permissions != nil:
		return dialog.Permissions.Microphone.Status
	case dialog.Appearance != nil:
		if dialog.Appearance.ReduceMotion {
			return i18n.T("Reduce motion")
		}
		return i18n.T("Appearance")
	case dialog.Overlay != nil:
		if dialog.Overlay.Position == 1 && dialog.Overlay.LiveLayout == 1 {
			return i18n.T("Words as you speak")
		}
		return i18n.T("Preview")
	case dialog.Shortcuts != nil:
		if !dialog.Shortcuts.AccessibilityInstalled {
			return i18n.T("Open Permissions")
		}
		for _, row := range dialog.Shortcuts.Rows {
			if len(row.Problems) > 0 {
				return row.Problems[0]
			}
		}
		return dialog.Shortcuts.Rows[0].KeyText
	case dialog.Storage != nil:
		storage := dialog.Storage
		if dialog.Privacy.ClearHistoryAsk {
			return i18n.T("Clear history?")
		}
		if storage.ResetAsk == "settings" {
			return i18n.T("Reset all settings?")
		}
		if storage.ResetAsk == "everything" {
			return i18n.T("Erase everything?")
		}
		if storage.Moving {
			return storage.MoveProgressText
		}
		if storage.ModelMoving {
			return storage.ModelMoveText
		}
		if storage.MoveError != "" {
			return storage.MoveError
		}
		if storage.Report == nil {
			return i18n.T("Measuring…")
		}
		return storage.Report.DataSize
	case dialog.Privacy != nil:
		privacy := dialog.Privacy
		if privacy.HistoryAccess.LastRead != "" {
			return privacy.HistoryAccess.LastRead
		}
		return i18n.T("Other programs")
	case dialog.About != nil:
		about := dialog.About
		if about.SelfChecking || len(about.Checks) > 0 || len(about.Rows) < 4 {
			return i18n.T("Report a problem")
		}
		return about.Rows[0].Value
	}
	return i18n.T("Find in settings")
}

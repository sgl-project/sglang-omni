package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/hehehai/actnowkit/shortcuts"
	"github.com/sgl-project/sglang-omni/Voxt/internal/codexauth"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

func TestMeetingViewStateGolden(t *testing.T) {
	previousLocale := i18n.Locale()
	previousZone := time.Local
	// The golden timestamps use UTC-8; a fixed zone reproduces them without host tzdata.
	time.Local = time.FixedZone("fixture", -8*60*60)
	t.Cleanup(func() {
		i18n.SetLocale(previousLocale)
		time.Local = previousZone
	})
	if runtime.GOOS == "windows" && os.Getenv("VOXTNEW_UPDATE_GOLDEN") == "1" {
		t.Fatal("keep the shared macOS fixtures intact and review testdata/platform/windows-*.json instead")
	}
	scenarios := meetingFixtureScenarios()
	names := map[string]bool{}
	for _, scenario := range scenarios {
		if names[scenario.name] {
			t.Fatalf("duplicate scenario %q", scenario.name)
		}
		names[scenario.name] = true
	}
	for _, locale := range i18n.Supported() {
		i18n.SetLocale(locale)
		var rules windowsExpectations
		if runtime.GOOS == "windows" {
			rules = readWindowsExpectations(t, locale)
		}
		for _, scenario := range scenarios {
			t.Run(locale+"/"+scenario.name, func(t *testing.T) {
				for index := 1; index < len(scenario.page.List); index++ {
					previous, current := scenario.page.List[index-1], scenario.page.List[index]
					if previous.CreatedAt.Before(current.CreatedAt) || previous.CreatedAt.Equal(current.CreatedAt) && previous.ID < current.ID {
						t.Fatalf("meetings %q and %q are not in production order", previous.ID, current.ID)
					}
				}
				fixture := buildMeetingFixture(t, scenario, locale)
				if page := fixture.Page; page != nil {
					if page.Detail != nil {
						selected := 0
						for _, item := range page.Items {
							if item.Meeting != nil && item.Meeting.Selected {
								selected++
								if item.Meeting.ID != page.Detail.ID {
									t.Fatalf("selected meeting %q differs from open detail %q", item.Meeting.ID, page.Detail.ID)
								}
							}
						}
						if selected != 1 {
							t.Fatalf("open detail %q has %d selected rows, want 1", page.Detail.ID, selected)
						}
					}
					if page.HasMore && page.MeetingCount < meetingsPageSize {
						t.Fatalf("paginated fixture has %d meetings, want at least %d", page.MeetingCount, meetingsPageSize)
					}
				}
				data, err := json.MarshalIndent(fixture, "", "  ")
				if err != nil {
					t.Fatal(err)
				}
				data = append(data, '\n')
				path := filepath.Join("testdata", "meeting", locale, scenario.name+".json")
				if os.Getenv("VOXTNEW_UPDATE_GOLDEN") == "1" {
					if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
						t.Fatal(err)
					}
					if err := os.WriteFile(path, data, 0o644); err != nil {
						t.Fatal(err)
					}
					return
				}
				want, err := os.ReadFile(path)
				if err != nil {
					t.Fatal(err)
				}
				if runtime.GOOS == "windows" {
					// Apply the platform mapping to the reference only. The
					// actual window must already contain native Windows labels.
					want = fixturePlatformText(rules.apply(t, scenario.name, want))
					if !reflect.DeepEqual(platformObject(t, data), platformObject(t, want)) {
						t.Fatalf("Windows fixture differs at %s/%s\n--- want\n%s\n--- got\n%s", locale, scenario.name, want, data)
					}
				} else if !bytes.Equal(data, want) {
					t.Fatalf("fixture differs; regenerate with VOXTNEW_UPDATE_GOLDEN=1 go test -run '^TestMeetingViewStateGolden$' ./app\n--- want\n%s\n--- got\n%s", want, data)
				}
			})
		}
	}
}

func buildMeetingFixture(t *testing.T, scenario meetingFixtureScenario, locale string) meetingFixtureState {
	t.Helper()
	i18n.SetLocale(locale)
	fixture := meetingFixtureState{Name: scenario.name, Kind: scenario.kind}
	translator := i18n.NewTranslator(locale)
	switch scenario.kind {
	case "overlay":
		state := buildMeetingOverlayViewState(translator, scenario.snapshot, scenario.card)
		fixture.Overlay = &state
	case "page":
		state := buildMeetingsViewState(translator, scenario.page)
		fixture.Page = &state
	case "start":
		state := buildMeetingStartViewState(translator, scenario.err)
		fixture.Start = &state
	case "voice-primitives":
		fixture.VoicePrimitives = &voicePrimitivesDemoState{Title: "Voice surfaces: building blocks", Level: 0.6, Progress: 0.4}
	case "meeting-ask":
		state := buildMeetingAskViewState(translator, meetingAppNameFor(translator, scenario.ask), scenario.askMenu)
		if why := scenario.askCaptions; why != "" {
			state = buildCaptionOfferViewState(translator, translator.T(why, "Keynote"), scenario.askMenu)
		}
		fixture.Ask = &state
	case "history":
		if scenario.historyProblem != "" {
			scenario.history = historyFixtureProblemInput(scenario.historyProblem)
		}
		state := buildHistoryViewState(translator, scenario.history)
		fixture.History = &state
	case "history-settings":
		state := buildHistorySettingsViewState(translator, scenario.historySettings)
		fixture.HistorySettings = &state
	case "history-access":
		state := buildHistoryAccessViewState(translator, scenario.historyAccess)
		fixture.HistoryAccess = &state
	case "session-overlay":
		_, state, seed := driveSessionFixture(t, *scenario.session, locale)
		fixture.Session, fixture.SessionUI = state, seed
	case "updates-settings":
		state := buildUpdatesViewState(translator, scenario.updates)
		fixture.UpdatesSettings = &state
	case "updates-release":
		state := buildReleaseViewState(translator, scenario.release)
		fixture.UpdatesRelease = &state
	case "home":
		scenario.home.Readiness = buildHomeReadinessList(translator, scenario.home.Features, scenario.homeReadiness)
		state := buildHomeViewState(translator, scenario.home)
		fixture.Home = &state
	case "onboarding":
		input := scenario.onboarding
		switch scenario.onboardingBlocker {
		case "language":
			input.Blocker = &sessionNotice{text: translator.T("No language model is set up."), action: actionLanguage}
		case "speech-wait":
			notice := &sessionNotice{text: translator.T("The speech model is still downloading (%d%%).", 33), action: actionModels}
			input.Blocker, input.SpeechWait = notice, notice
		case "blocked":
			input.Block = &sessionNotice{text: translator.T("No speech model is installed."), more: "fixture blocker detail", action: actionModels}
		}
		if scenario.onboardingConflict {
			input.Conflicts = []shortcuts.Conflict{{
				Mine: shortcuts.Shortcut{ID: string(store.KindTranscribe)}, Other: shortcuts.Holder{Name: "AudioSmith"}, Theirs: shortcuts.Shortcut{ID: string(store.KindTranscribe)},
			}}
		}
		if scenario.onboardingHint {
			input.Hint = translator.T("That was the %s shortcut. This step tests %s (%s).", onboardingKindTitle(translator, store.KindTranslate), onboardingKindTitle(translator, store.KindTranscribe), uitext.HotkeyTextFor(i18n.NewTranslator("en"), "RightOption"))
		}
		if problem := input.Session.Problem; problem != nil && problem.Code == session.ProblemSpeechWait {
			problem.Err = errors.New(translator.T("The speech model is still downloading (%d%%).", 33))
		}
		localizeOnboardingViewStateInput(translator, &input)
		state := buildOnboardingViewState(translator, input)
		fixture.Onboarding = &state
	case "appenhance":
		if scenario.appEnhancementURLCheck {
			group, _ := scenario.appEnhancement.Rules.Group(scenario.appEnhancement.SelectedID)
			scenario.appEnhancement.URLError = appEnhancementURLError(translator, group, scenario.appEnhancement.URLInput)
		}
		if scenario.appEnhancementAutoKeyCheck {
			scenario.appEnhancement.AutoKeyError = appEnhancementCustomAutoKeyError(translator, scenario.appEnhancement.AutoKeyText)
		}
		state := buildAppEnhancementViewState(translator, scenario.appEnhancement)
		fixture.AppEnhancement = &state
		if scenario.appEnhancementLibrary {
			for _, group := range scenario.appEnhancement.Rules.Groups {
				detailInput := appEnhancementViewStateInput{
					CustomBrowsers: scenario.appEnhancement.CustomBrowsers, Apps: scenario.appEnhancement.Apps, AutoKeyText: group.AutoKey,
				}
				fixture.AppEnhancementDetails = append(fixture.AppEnhancementDetails, buildAppEnhancementGroupDetail(translator, group, detailInput))
			}
		}

	case "dictionary":
		state := buildDictionaryViewState(translator, scenario.dictionary)
		fixture.Dictionary = &state
	case "notes":
		state := buildNotesViewState(translator, scenario.notes)
		fixture.Notes = &state
	case "snippets":
		fixture.Snippets, fixture.SnippetsUI = buildSnippetsFixture(translator, scenario.snippets)
	case "sglive-page":
		fixture.SGLivePage = buildSGLivePageFixture(t, scenario.sglivePage)
	case "remote":
		localizeRemotePageInput(&scenario.remote, translator)
		state := buildRemotePageViewState(translator, scenario.remote)
		fixture.Remote = &state
	case "remote-cards":
		state := buildRemoteCardsViewState(translator, scenario.remoteCards)
		fixture.RemoteCards = &state
	case "remote-dialog":
		input := *scenario.remoteDialog
		dialog := *input.Dialog
		input.Dialog = &dialog
		localizeRemoteDialogInput(&input, translator)
		if scenario.err != nil {
			if input.Service.signIn {
				input.ChatLogin.err, input.ChatLogin.more = chatgptLoginTextFor(translator, scenario.err)
				var loginError *codexauth.Error
				if errors.As(scenario.err, &loginError) {
					input.ChatLogin.code = string(loginError.Kind)
				}
			} else {
				dialog.err, dialog.errMore = uitext.ModelErrorTextFor(translator, scenario.err)
			}
		}
		state := buildRemoteDialogViewState(translator, input)
		fixture.RemoteDialog = &state
	case "remote-debug":
		input := scenario.remoteDebug
		if input.UI == nil {
			input.UI = &llmDebugState{}
		}
		localizeRemoteDebugInput(&input, translator)
		state := buildLLMDebugViewState(translator, input)
		fixture.RemoteDebug = &state
	case "models":
		if scenario.modelsProblem != "" {
			_, code := networkProxyValueFor(scenario.models.NetworkForm)
			if code != scenario.modelsProblem {
				t.Fatalf("%s: proxy validation returned %q, want %q", scenario.name, code, scenario.modelsProblem)
			}
			scenario.models.NetworkForm.proxyErr = networkProxyProblemTextFor(translator, code)
		}
		state := buildModelsViewState(translator, scenario.models)
		fixture.Models = &state
	case "feature":
		state := buildFeatureFixtureViewState(translator, scenario.feature)
		fixture.Feature = &state
	case "settings":
		state := buildSettingsFixture(t, scenario.settings)
		fixture.Settings = &state
	case "meeting-settings":
		state := buildMeetingSettingsFixture(t, scenario.meetingSettings)
		fixture.MeetingSettings = &state
	case "shortcut-prompt":
		state := buildShortcutPromptFixture(t, scenario.shortcutPrompt)
		fixture.ShortcutPrompt = &state
	case "shell", "shell-nav", "shell-notices", "shell-logs", "shell-palette", "shell-sheet", "shell-announcement":
		return buildShellFixture(t, scenario, locale)
	case "key-recorder":
		state := scenario.keyRecorder
		state.Label, state.Text = translator.T(state.Label), translator.T(state.Text)
		if state.Refused {
			state.Text = translator.X("shortcut", "Used by %s", translator.T("Transcribe"))
		}
		fixture.KeyRecorder = &state
	default:
		t.Fatalf("unknown fixture kind %q", scenario.kind)
	}
	return fixture
}

func TestMeetingFixtureCoverage(t *testing.T) {
	scenarios := meetingFixtureScenarios()
	scenarioNames := map[string]bool{}
	for _, scenario := range scenarios {
		scenarioNames[scenario.name] = true
	}
	for _, locale := range i18n.Supported() {
		fixtures := readMeetingFixtures(t, locale)
		if len(fixtures) != len(scenarios) {
			t.Errorf("%s has %d fixtures, want %d", locale, len(fixtures), len(scenarios))
		}
		for name := range scenarioNames {
			if _, ok := fixtures[name]; !ok {
				t.Errorf("%s: missing fixture %s.json", locale, name)
			}
		}
		for name, fixture := range fixtures {
			if !scenarioNames[name] {
				t.Errorf("%s: orphan fixture %s.json", locale, name)
			}
			if fixture.Name != name {
				t.Errorf("%s/%s: embedded name is %q", locale, name, fixture.Name)
			}
		}
		checkMeetingFixtureValues(t, locale, fixtures)
	}
}

func readMeetingFixtures(t *testing.T, locale string) map[string]meetingFixtureState {
	t.Helper()
	directory := filepath.Join("testdata", "meeting", locale)
	entries, err := os.ReadDir(directory)
	if err != nil {
		t.Fatal(err)
	}
	fixtures := map[string]meetingFixtureState{}
	for _, entry := range entries {
		if entry.IsDir() || filepath.Ext(entry.Name()) != ".json" {
			continue
		}
		name := strings.TrimSuffix(entry.Name(), ".json")
		data, err := os.ReadFile(filepath.Join(directory, entry.Name()))
		if err != nil {
			t.Fatal(err)
		}
		if meetingFixtureAdapt != nil {
			data = meetingFixtureAdapt(data)
		}
		decoder := json.NewDecoder(bytes.NewReader(data))
		decoder.DisallowUnknownFields()
		var fixture meetingFixtureState
		if err := decoder.Decode(&fixture); err != nil {
			t.Fatalf("%s/%s: %v", locale, entry.Name(), err)
		}
		fixtures[name] = fixture
	}
	return fixtures
}

func checkMeetingFixtureValues(t *testing.T, locale string, fixtures map[string]meetingFixtureState) {
	t.Helper()
	states := map[string]bool{}
	modes := map[string]bool{}
	sources := map[string]bool{}
	problems := map[string]bool{}
	startGuidance := map[string]bool{}
	statuses := map[string]bool{}
	storeModes := map[string]bool{}
	segmentSources := map[string]bool{}
	for _, fixture := range fixtures {
		if overlay := fixture.Overlay; overlay != nil {
			states[overlay.State] = true
			if overlay.Mode != "" {
				modes[overlay.Mode] = true
			}
			for _, row := range overlay.Rows {
				if row.Source != "" { // a caption is of either
					sources[row.Source] = true
				}
			}
			if overlay.Problem != nil {
				problems[overlay.Problem.Key] = true
			}
		}
		if page := fixture.Page; page != nil {
			for _, item := range page.Items {
				if item.Meeting != nil {
					statuses[item.Meeting.StatusCode] = true
					storeModes[item.Meeting.ModeCode] = true
				}
			}
			if page.Detail != nil {
				for _, segment := range page.Detail.Segments {
					segmentSources[segment.Source] = true
				}
			}
		}
		if fixture.Start != nil {
			startGuidance[fixture.Start.Code] = true
		}
	}
	delete(states, "")
	assertMeetingFixtureSet(t, locale+" states", meetingTypedConstants(t, "internal/meeting/types.go", "State"), states)
	assertMeetingFixtureSet(t, locale+" modes", meetingTypedConstants(t, "internal/meeting/types.go", "Mode"), modes)
	assertMeetingFixtureSet(t, locale+" sources", meetingTypedConstants(t, "internal/meeting/types.go", "Source"), sources)
	assertMeetingFixtureSet(t, locale+" store statuses", meetingTypedConstants(t, "internal/store/store.go", "MeetingStatus"), statuses)
	assertMeetingFixtureSet(t, locale+" store modes", meetingTypedConstants(t, "internal/store/store.go", "MeetingMode"), storeModes)
	assertMeetingFixtureSet(t, locale+" segment sources", meetingTypedConstants(t, "internal/store/store.go", "SegmentSource"), segmentSources)
	problemValues := meetingNamedConstants(t, "internal/meeting/problems.go", "ProblemKey")
	degradedPrefix := meeting.ProblemKeyTrackDegraded
	delete(problemValues, meeting.ProblemKeyTrackDegraded)
	for source := range meetingTypedConstants(t, "internal/meeting/types.go", "Source") {
		problemValues[degradedPrefix+source] = true
	}
	assertMeetingFixtureSet(t, locale+" problem codes", problemValues, problems)
	guidanceValues := meetingNamedConstants(t, "internal/meeting/types.go", "Guidance")
	for required := range guidanceValues {
		if !startGuidance[required] {
			t.Errorf("%s: no start fixture for %s", locale, required)
		}
	}
}

func assertMeetingFixtureSet(t *testing.T, label string, required, actual map[string]bool) {
	t.Helper()
	for value := range required {
		if !actual[value] {
			t.Errorf("%s: missing %s", label, value)
		}
	}
	for value := range actual {
		if !required[value] {
			t.Errorf("%s: unexpected %s", label, value)
		}
	}
}

func meetingTypedConstants(t *testing.T, path, typeName string) map[string]bool {
	t.Helper()
	return meetingConstants(t, path, func(spec *ast.ValueSpec) bool {
		identifier, ok := spec.Type.(*ast.Ident)
		return ok && identifier.Name == typeName
	})
}

func meetingNamedConstants(t *testing.T, path, prefix string) map[string]bool {
	t.Helper()
	return meetingConstants(t, path, func(spec *ast.ValueSpec) bool {
		for _, name := range spec.Names {
			if strings.HasPrefix(name.Name, prefix) {
				return true
			}
		}
		return false
	})
}

func meetingConstants(t *testing.T, path string, include func(*ast.ValueSpec) bool) map[string]bool {
	t.Helper()
	syntax, err := parser.ParseFile(token.NewFileSet(), path, nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	values := map[string]bool{}
	for _, declaration := range syntax.Decls {
		general, ok := declaration.(*ast.GenDecl)
		if !ok || general.Tok != token.CONST {
			continue
		}
		for _, rawSpec := range general.Specs {
			spec := rawSpec.(*ast.ValueSpec)
			if !include(spec) {
				continue
			}
			for _, value := range spec.Values {
				literal, ok := value.(*ast.BasicLit)
				if !ok || literal.Kind != token.STRING {
					continue
				}
				text, err := strconv.Unquote(literal.Value)
				if err != nil {
					t.Fatal(err)
				}
				values[text] = true
			}
		}
	}
	if len(values) == 0 {
		t.Fatalf("%s: no constants found", path)
	}
	return values
}

// fixturePlatformText normalizes a fixture's platform-rendered strings
// (shortcut glyphs, system names, privacy deep links) so macOS-generated
// fixtures also match a Windows run: the same adaptation the fixtures
// get at read time.
func fixturePlatformText(data []byte) []byte {
	return adaptMeetingFixtureTestdata(data)
}

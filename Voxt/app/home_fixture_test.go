package main

import (
	"go/ast"
	"go/parser"
	"go/token"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestHomeFixtureCoverage(t *testing.T) {
	for _, locale := range i18n.Supported() {
		checkHomeFixtureValues(t, locale, readMeetingFixtures(t, locale))
	}
}

func checkHomeFixtureValues(t *testing.T, locale string, fixtures map[string]meetingFixtureState) {
	t.Helper()
	for _, name := range []string{
		"home-loading", "home-empty", "home-normal", "home-error", "home-history-off", "home-history-off-empty",
		"home-month", "home-next", "home-recent", "home-llm-failed", "home-speech-missing",
		"home-speech-on-disk", "home-speech-downloading", "home-speech-dictation-auto", "home-speech-dictation-explicit",
		"home-permissions-unchecked", "home-access-missing", "home-shortcut-missing", "home-shortcut-double", "home-shortcut-long",
		"home-shortcut-waiting", "home-shortcut-carbon",
	} {
		if _, ok := fixtures[name]; !ok {
			t.Errorf("%s: missing required home fixture %s", locale, name)
		}
	}
	for name, fixture := range fixtures {
		if fixture.Home != nil && fixture.Home.Activity == nil && name != "home-loading" {
			t.Errorf("%s: %s has no activity calendar", locale, name)
		}
	}
	fixes := map[string]bool{}
	for _, fixture := range fixtures {
		home := fixture.Home
		if home == nil {
			continue
		}
		for _, readiness := range append(append([]homeReadinessViewState{}, home.Missing...), home.Ready...) {
			if readiness.Fix != "" {
				fixes[readiness.Fix] = true
			}
		}
		for _, model := range home.Models {
			if model.Fix != "" {
				fixes[model.Fix] = true
			}
		}
	}
	assertMeetingFixtureSet(t, locale+" home readiness actions", meetingNamedConstants(t, "app/home_actions.go", "homeFix"), fixes)

	for name := range homePermissionConstantNames(t) {
		fixture := "home-microphone-" + strings.ToLower(name)
		if _, ok := fixtures[fixture]; !ok {
			t.Errorf("%s: missing fixture %s for microphone state %s", locale, fixture, name)
		}
	}
	helperStates, helperReasons := map[string]bool{}, map[string]bool{}
	problemCodes, triggers := map[string]bool{}, map[string]bool{}
	for _, scenario := range meetingFixtureScenarios() {
		if scenario.kind != "home" {
			continue
		}
		helperStates[string(scenario.homeReadiness.Helper.State)] = true
		if reason := scenario.homeReadiness.Helper.Reason; reason != "" {
			helperReasons[string(reason)] = true
		}
		for _, problem := range hotkey.Check(scenario.home.Features) {
			if problem.Feature == hotkey.Transcribe && problem.Index == 0 {
				problemCodes[problem.Code] = true
			}
		}
		if hotkeys := hotkey.HotkeysOf(scenario.home.Features, hotkey.Transcribe); len(hotkeys) > 0 {
			trigger := hotkeys[0].Trigger
			if trigger == "" {
				trigger = settings.TriggerTap
			}
			triggers[trigger] = true
		}
	}
	assertMeetingFixtureSet(t, locale+" home helper states", meetingTypedConstants(t, "internal/helper/helper.go", "State"), helperStates)
	assertMeetingFixtureSet(t, locale+" home helper reasons", meetingTypedConstants(t, "internal/helper/helper.go", "FailReason"), helperReasons)
	requiredProblems := meetingNamedConstants(t, "internal/hotkey/check.go", "Problem")
	// Check reports duplicates and conflicts on a later binding. Home reads only
	// Transcribe's first binding, so those two codes cannot reach this view.
	delete(requiredProblems, hotkey.ProblemDuplicate)
	delete(requiredProblems, hotkey.ProblemConflict)
	delete(requiredProblems, hotkey.ProblemNoFn) // Windows alone reports it (TestCheckWindowsFn); the fixtures are made on macOS
	assertMeetingFixtureSet(t, locale+" home shortcut problems", requiredProblems, problemCodes)
	assertMeetingFixtureSet(t, locale+" home shortcut triggers", meetingNamedConstants(t, "internal/settings/settings.go", "Trigger"), triggers)
}

func homePermissionConstantNames(t *testing.T) map[string]bool {
	t.Helper()
	syntax, err := parser.ParseFile(token.NewFileSet(), "internal/permission/permission.go", nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	names := map[string]bool{}
	for _, declaration := range syntax.Decls {
		general, ok := declaration.(*ast.GenDecl)
		if !ok || general.Tok != token.CONST {
			continue
		}
		permissionStates := false
		for _, rawSpec := range general.Specs {
			spec := rawSpec.(*ast.ValueSpec)
			if identifier, ok := spec.Type.(*ast.Ident); ok && identifier.Name == "State" {
				permissionStates = true
			}
			if permissionStates {
				for _, name := range spec.Names {
					names[name.Name] = true
				}
			}
		}
	}
	if len(names) == 0 {
		t.Fatal("no permission states found")
	}
	return names
}

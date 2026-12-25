package main

import (
	"slices"
	"testing"
)

func TestFeatureDemoActionControls(t *testing.T) {
	for _, test := range []struct {
		name    string
		fixture string
		prepare func(*meetingDemoHost)
		steps   []historyDemoStep
		want    []string
		check   func(*testing.T, *meetingDemoHost)
	}{
		{name: "permissions", fixture: "en/feature-no-accessibility", steps: historySteps("Open Permissions"), want: []string{"openFeaturePermissions"}},
		{name: "speech models", fixture: "en/feature-models-none", steps: historySteps("Choose a model…"), want: []string{"openFeatureSpeechModels"}},
		{name: "language models", fixture: "en/feature-models-none", steps: historySteps("Set up…"), want: []string{"openFeatureLanguageModels"}},
		{name: "enhance", fixture: "en/feature-normal", steps: historySteps("AI polish"), want: []string{"setFeatureEnhance false"}},
		{name: "target", fixture: "en/feature-translate-normal", steps: []historyDemoStep{{label: "Translate into"}, {label: "Japanese", click: true}}, want: []string{`selectFeatureTarget "ja"`}},
		{name: "target warning", fixture: "en/feature-translate-target-warning", steps: historySteps("Add {{TARGET_LANGUAGE}} to the prompt"), want: []string{"addFeatureTargetVariable"}},
		{name: "restore rules", fixture: "en/feature-translate-target-warning", prepare: func(host *meetingDemoHost) { host.feature.lab = true },
			steps: historySteps("Rules for Translate"), check: func(t *testing.T, host *meetingDemoHost) {
				if host.lab.sheet.id != "rules.translate" || !host.lab.sheet.open {
					t.Fatalf("sheet %+v", host.lab.sheet)
				}
			}},
	} {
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
			for _, step := range test.steps {
				step.label = platformText(step.label)
				var err error
				switch {
				case step.command == "replace":
					tester.Command("selectAll")
					tester.Type(step.text)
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
			if test.check != nil {
				test.check(t, host)
			}
		})
	}
}

package main

import (
	"slices"
	"testing"
)

func TestHomeDemoActionControls(t *testing.T) {
	for _, test := range []struct {
		name    string
		fixture string
		steps   []historyDemoStep
		want    []string
	}{
		{name: "share stats", fixture: "en/home-normal", steps: historySteps("Share"), want: []string{"openInsightsShare"}},
		{name: "recent copy", fixture: "en/home-recent", steps: historySteps("Copy: Transcribe in Slack, 2 minutes ago"), want: []string{`copyHistoryText "The design review moves to Thursday."`}},
		{name: "recent open", fixture: "en/home-recent", steps: []historyDemoStep{{label: "The design review moves to Thursday.", click: true}}, want: []string{"navigate /history", "openHistoryDetail slack"}},
		{name: "add shortcut", fixture: "en/home-shortcut-missing", steps: historySteps("Add a shortcut to start"), want: []string{"addHomeShortcut"}},
		{name: "first step", fixture: "en/home-normal", steps: historySteps("Add names you use: Open Dictionary"), want: []string{"startHomeStep dictionary"}},
		{name: "hide the suggestion", fixture: "en/home-next", steps: historySteps("Not now"), want: []string{"hideHomeNext meetings"}},
		{name: "speech download", fixture: "en/home-speech-missing", steps: historySteps("Hears your voice: Download (2.5 GB)"), want: []string{"fixHomeReadiness download-speech"}},
		{name: "speech on disk", fixture: "en/home-speech-on-disk", steps: historySteps("Hears your voice: Open Models"), want: []string{"fixHomeReadiness speech-models"}},
		{name: "speech downloading", fixture: "en/home-speech-downloading", steps: historySteps("Hears your voice: Open Models"), want: []string{"fixHomeReadiness speech-models"}},
		{name: "language models", fixture: "en/home-llm-missing", steps: historySteps("Polishes, translates and writes: Set up…"), want: []string{"fixHomeReadiness language-models"}},
		{name: "microphone ask", fixture: "en/home-microphone-notdetermined", steps: historySteps("Microphone: Ask now"), want: []string{"fixHomeReadiness microphone"}},
		{name: "microphone permissions", fixture: "en/home-microphone-denied", steps: historySteps("Microphone: Open Permissions"), want: []string{"fixHomeReadiness permissions"}},
		{name: "accessibility permissions", fixture: "en/home-access-missing", steps: historySteps("Accessibility: Open Permissions"), want: []string{"fixHomeReadiness permissions"}},
		{name: "shortcut settings", fixture: "en/home-shortcut-missing", steps: historySteps("Shortcut: Open Transcribe"), want: []string{"fixHomeReadiness transcribe"}},
		{name: "helper restart", fixture: "en/home-helper-stopped", steps: historySteps("Helper: Restart helper"), want: []string{"fixHomeReadiness restart-helper"}},
		{name: "app relaunch", fixture: "en/home-helper-reason-updated", steps: historySteps("Helper: Restart Voxt"), want: []string{"fixHomeReadiness relaunch"}},
	} {
		t.Run(test.name, func(t *testing.T) {
			host, err := loadMeetingDemoHost("testdata/meeting")
			if err != nil {
				t.Fatal(err)
			}
			selectMeetingDemoFixture(t, host, test.fixture)
			tester := newMeetingDemoTester(t, host)
			for _, step := range test.steps {
				step.label = platformText(step.label)
				if r, ok := tester.Find(step.label); ok && r.Y > 600 {
					scrollToText(tester, step.label)
					frames(tester)
				}
				var err error
				switch {
				case step.context:
					err = tester.RightClick(step.label)
				case step.menu:
					err = tester.ChooseMenuItem(step.label)
				case step.click:
					err = tester.Click(step.label)
				default:
					err = tester.ClickControl(step.label)
				}
				if err != nil {
					t.Fatalf("%s: %v (controls %q)", step.label, err, tester.AccessLabels())
				}
				tester.Advance(shareSparkleLength)
				frames(tester)
			}
			if !slices.Equal(host.calls, test.want) {
				t.Fatalf("calls %q, want %q", host.calls, test.want)
			}
		})
	}
}

func TestHomeDemoUsage(t *testing.T) {
	host, err := loadMeetingDemoHost("testdata/meeting")
	if err != nil {
		t.Fatal(err)
	}
	selectMeetingDemoFixture(t, host, "en/home-normal")
	tester := newMeetingDemoTester(t, host)
	for _, text := range []string{"Activity", "Me and Voxt, lately", "Share", "151", "Fixture speech model", "Get the most out of Voxt", "1 of 5 done"} {
		if !tester.HasText(text) {
			t.Errorf("no %q in %q", text, tester.Texts())
		}
	}
	for _, text := range []string{"Recent results", "Try it", "By feature", "Last 30 days", "Looking back", "View activity details", "Show overview", "Earlier weeks", "30 days", "Latency"} {
		if tester.HasText(text) {
			t.Errorf("removed Home section %q is still visible", text)
		}
	}

	selectMeetingDemoFixture(t, host, "en/home-error")
	tester = newMeetingDemoTester(t, host)
	if !tester.HasText("Could not read the history.") {
		t.Fatalf("history-error Home: %q", tester.Texts())
	}

	selectMeetingDemoFixture(t, host, "en/home-history-off")
	tester = newMeetingDemoTester(t, host)
	if !tester.HasText("History is off, so nothing shows here") || tester.HasText("characters a minute") || tester.HasText("View activity details") || tester.HasText("Me and Voxt, lately") {
		t.Fatalf("history-off Home: %q", tester.Texts())
	}
}

func TestHomeDemoHidesFeatureTry(t *testing.T) {
	host, err := loadMeetingDemoHost("testdata/meeting")
	if err != nil {
		t.Fatal(err)
	}
	selectMeetingDemoFixture(t, host, "en/home-empty")
	tester := newMeetingDemoTester(t, host)
	if tester.HasText("Try it") {
		t.Fatal("the feature-owned Try card leaked into the Home demo")
	}
}

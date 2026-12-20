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
		{name: "guide", fixture: "en/home-empty", steps: historySteps("Open setup guide"), want: []string{"openHomeGuide"}},
		{name: "add shortcut", fixture: "en/home-shortcut-missing", steps: historySteps("Add a shortcut to start"), want: []string{"addHomeShortcut"}},
		{name: "activity pages", fixture: "en/home-normal", steps: historySteps("Earlier weeks"), want: []string{"activityBack"}},
		{name: "speech download", fixture: "en/home-speech-missing", steps: historySteps("Speech recognition: Download (2.5 GB)"), want: []string{"fixHomeReadiness download-speech"}},
		{name: "speech on disk", fixture: "en/home-speech-on-disk", steps: historySteps("Speech recognition: Open Speech models"), want: []string{"fixHomeReadiness speech-models"}},
		{name: "speech downloading", fixture: "en/home-speech-downloading", steps: historySteps("Speech recognition: Open Speech models"), want: []string{"fixHomeReadiness speech-models"}},
		{name: "language models", fixture: "en/home-llm-missing", steps: historySteps("Language model: Open Language models"), want: []string{"fixHomeReadiness language-models"}},
		{name: "microphone ask", fixture: "en/home-microphone-notdetermined", steps: historySteps("Microphone: Ask now"), want: []string{"fixHomeReadiness microphone"}},
		{name: "microphone permissions", fixture: "en/home-microphone-denied", steps: historySteps("Microphone: Open Permissions"), want: []string{"fixHomeReadiness permissions"}},
		{name: "accessibility permissions", fixture: "en/home-access-missing", steps: historySteps("Accessibility: Open Permissions"), want: []string{"fixHomeReadiness permissions"}},
		{name: "shortcut settings", fixture: "en/home-shortcut-missing", steps: historySteps("Shortcut: Open Transcribe"), want: []string{"fixHomeReadiness transcribe"}},
		{name: "helper restart", fixture: "en/home-helper-stopped", steps: historySteps("Helper: Restart helper"), want: []string{"fixHomeReadiness restart-helper"}},
		{name: "app relaunch", fixture: "en/home-helper-reason-updated", steps: historySteps("Helper: Restart Voxt"), want: []string{"fixHomeReadiness relaunch"}},
		{name: "fold looking back", fixture: "en/home-looking-back", steps: historySteps("Looking back"), want: []string{"setInsightsClosed true"}},
		{name: "open looking back", fixture: "en/home-looking-back-closed", steps: historySteps("Looking back"), want: []string{"setInsightsClosed false"}},
		{name: "share card", fixture: "en/home-normal", steps: historySteps("Share a card of Voxt and you"), want: []string{"openShare"}},
		{name: "share folded looking back", fixture: "en/home-looking-back-closed", steps: historySteps("Share a look back"), want: []string{"openInsightsShare"}},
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
				frames(tester)
				tester.Advance(shareSparkleLength) // Share opens once its stars have flown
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
	for _, text := range []string{"Today", "30 days", "Per minute", "Latency", "120", "150", "200", "2.0 s", "fixture-speech"} {
		if !tester.HasText(text) {
			t.Errorf("no %q in %q", text, tester.Texts())
		}
	}
	for _, text := range []string{"Recent results", "Try it", "By feature"} {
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
	if !tester.HasText("History is off, so nothing is counted.") || tester.HasText("Per minute") {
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

// TestLookingBackNumbersWhole: Looking back's cards never cut a number,
// its unit or its label ("226 characters a minute" was "2… characters a
// min…"), and they go four in a row while they fit, else two by two.
func TestLookingBackNumbersWhole(t *testing.T) {
	host, err := loadMeetingDemoHost("testdata/meeting")
	if err != nil {
		t.Fatal(err)
	}
	selectMeetingDemoFixture(t, host, "en/home-looking-back")
	tester := newMeetingDemoTester(t, host)
	widths := func() (number, unit float32) {
		t.Helper()
		frames(tester)
		n, ok := tester.Find("226")
		u, ok2 := tester.Find("characters a minute")
		if !ok || !ok2 {
			t.Fatalf("no speed card: %q", tester.Texts())
		}
		return n.W, u.W
	}
	number, unit := widths() // the demo's own window: room for all four
	label := func() float32 {
		t.Helper()
		l, ok := tester.Find("Time spoken")
		if !ok {
			t.Fatalf("label cut: %q", tester.Texts())
		}
		return l.W
	}
	whole := label()
	// rows is how many rows the four cards take, by their numbers' tops.
	rows := func() int {
		t.Helper()
		tops := map[float32]bool{}
		for _, text := range []string{"2,220", "42", "226", "9"} {
			r, ok := tester.Find(text)
			if !ok {
				t.Fatalf("no %q: %q", text, tester.Texts())
			}
			tops[r.Y] = true
		}
		return len(tops)
	}
	// The widths of the 2→1 flip are the font's: the checks are the
	// invariant (tight: two by two, wide: four in a row, one flip
	// between, no truncation at any width).
	tester.SetSize(400, 700)
	if got := rows(); got != 2 {
		t.Errorf("400 wide: the cards take %d rows, want 2", got)
	}
	flip := 0
	for width := 400; width <= 740; width += 20 {
		tester.SetSize(width, 700)
		if n, u := widths(); n < number-1 || u < unit-1 { // a pixel of rounding
			t.Errorf("%d wide: the speed is %.0f and its unit %.0f wide, want %.0f and %.0f", width, n, u, number, unit)
		}
		if l := label(); l < whole-1 {
			t.Errorf("%d wide: Time spoken is %.0f wide, want %.0f", width, l, whole)
		}
		switch got := rows(); {
		case got != 2 && got != 1:
			t.Errorf("%d wide: the cards take %d rows", width, got)
		case got == 1 && flip == 0:
			flip = width
		case got == 2 && flip != 0:
			t.Errorf("%d wide: back to two rows after the flip at %d", width, flip)
		}
	}
	if flip == 0 {
		t.Error("the cards never go four in a row by 740 wide")
	}
}

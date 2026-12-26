package main

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/pages/home"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// The opening plays at the first start and at the first of each major
// version, and a completed setup returns to the main interface after it.
func TestOpeningPlaysOncePerVersion(t *testing.T) {
	directory := testDir(t)
	for _, version := range []string{"2.1.3", "3.0.0"} {
		a, _, tester := newTestAppIn(t, directory)
		a.version = version
		a.updateSettings(func(s *settings.Settings) { s.Setup.Done = true })
		a.startOpening(false)
		a.maybeOnboard()
		frames(tester)
		if a.openingStarted.IsZero() || a.ob.open {
			t.Fatalf("version %s: a start must show the opening without the guide", version)
		}
		a.openingStarted = time.Now().Add(-a.openingLength())
		frames(tester)
		if !a.openingStarted.IsZero() || a.ob.open || has(tester, "Get started") {
			t.Fatalf("version %s: the opening did not return to the main interface", version)
		}
		a.startOpening(false)
		if !a.openingStarted.IsZero() {
			t.Fatalf("version %s: a later start replayed the opening", version)
		}
		a.life = &fakeWindow{} // closed with ⌘W, the app still running
		a.reopenWindow()       // the Dock icon
		frames(tester)
		if !a.openingStarted.IsZero() {
			t.Fatalf("version %s: reopening the window replayed the opening", version)
		}
	}
}

// A window that waits hidden at start (opened at login into the menu bar)
// skips the opening, which would play unseen.
func TestOpeningSkipsHiddenStart(t *testing.T) {
	a, _, tester := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) { s.Setup.Done = true })
	a.startOpening(true)
	frames(tester)
	if !a.openingStarted.IsZero() {
		t.Fatal("a hidden start played the opening")
	}
}

// With Settings → Appearance's opening off, a start goes straight to the
// main interface, and turning it on again plays it at the next start.
func TestOpeningOff(t *testing.T) {
	directory := testDir(t)
	a, _, tester := newTestAppIn(t, directory)
	if !a.prefs.Appearance.Opening {
		t.Fatal("the opening must be on by default")
	}
	a.updateSettings(func(s *settings.Settings) { s.Setup.Done = true; s.Appearance.Opening = false })
	a.startOpening(false)
	frames(tester)
	if !a.openingStarted.IsZero() {
		t.Fatal("a start played the opening that Settings turned off")
	}
	a.updateSettings(func(s *settings.Settings) { s.Appearance.Opening = true })
	a, _, _ = newTestAppIn(t, directory)
	a.version = "2.1.3"
	a.startOpening(false)
	if a.openingStarted.IsZero() {
		t.Fatal("turned on again, the opening did not play at the next start")
	}
}

// The opening plays in the length the settings file chose (2 seconds unless
// chosen), along the same timeline; a length Voxt does not offer falls back to 2.
func TestOpeningLength(t *testing.T) {
	a, _, _ := newTestApp(t)
	if a.prefs.Appearance.OpeningMillis != settings.DefaultOpeningMillis || a.openingLength() != 2*time.Second {
		t.Fatalf("the opening lasts %v by default, want 2 s", a.openingLength())
	}
	a.updateSettings(func(s *settings.Settings) { s.Appearance.OpeningMillis = 1000 })
	a.openingStarted = time.Now().Add(-500 * time.Millisecond)
	if m := a.openingModel(false); m == nil || m.Elapsed < openingTimeline/2-100*time.Millisecond || m.Elapsed > openingTimeline/2+200*time.Millisecond {
		t.Errorf("half way through a 1-second opening: %+v, want half the timeline", m)
	}
	a.openingStarted = time.Now().Add(-time.Second)
	if a.openingModel(false) != nil {
		t.Error("a 1-second opening still plays after a second")
	}
	a.updateSettings(func(s *settings.Settings) { s.Appearance.OpeningMillis = 2500 })
	if a.prefs.Appearance.OpeningMillis != settings.DefaultOpeningMillis {
		t.Errorf("a length of 2.5 s was kept as %d ms", a.prefs.Appearance.OpeningMillis)
	}
}

// The opening's Voxt wears the day's hat, and none on an ordinary day.
func TestOpeningWearsTheDaysHat(t *testing.T) {
	a, _, _ := newTestApp(t)
	for day, want := range map[string]string{"2026-12-25": home.OutfitChristmas, "2026-07-01": ""} {
		now, err := time.ParseInLocation(time.DateOnly, day, time.Local)
		if err != nil {
			t.Fatal(err)
		}
		a.now = func() time.Time { return now }
		a.openingStarted = time.Now()
		if m := a.openingModel(false); m == nil || m.Outfit != want {
			t.Errorf("%s: %+v, want the hat %q", day, m, want)
		}
	}
}

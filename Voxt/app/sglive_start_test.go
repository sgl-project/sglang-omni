package main

import (
	"image/png"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/hehehai/actnowkit/sounds"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive/sglivetest"
)

// Read the notice as the overlay does when MyGo redraws it after a language change.
func (b *barApp) cachedNotice() *sessionNoticeViewState {
	b.refreshSessionOverlay(time.Now())
	return b.ov.projection.view.Notice
}

// TestSGLiveStartFeedback: a start is visible at once on the overlay, and a
// second shortcut press does not start another gateway.
func TestSGLiveStartFeedback(t *testing.T) {
	for _, from := range []string{"shortcut", "menu"} {
		t.Run(from, func(t *testing.T) {
			b := newBarApp(t, "")
			if from == "shortcut" {
				b.press()
			} else {
				for _, item := range b.trayItems() {
					if item.Label == "Open SGLive" {
						item.Click(item, nil)
						break
					}
				}
			}
			b.pump("the start", func() bool { return b.sgliveNow().Phase == sgliveStarting })
			if n := b.cachedNotice(); b.sgliveNow().Phase != sgliveStarting || n == nil || n.Text != "SGLive is starting…" || b.overlayModeNow() != ovNotice {
				t.Fatalf("start: %+v, notice %+v, overlay %s", b.sgliveNow(), n, b.overlayModeNow())
			}
			sequence := b.noticeSeq
			b.press() // an impatient second press
			if b.noticeSeq != sequence {
				t.Fatal("the second press replaced the starting notice")
			}
			b.phase(sgliveOpen)
			if runs := len(b.gateway.Runs(t)); runs != 1 {
				t.Fatalf("%d gateways after a second press", runs)
			}
			b.quit()
			b.noneLeft()
		})
	}
}

// TestSGLiveOpensWithTheSpareProcess: once Voxt runs, a process waits for the
// shortcut, without a key. Another setting or a closed bar makes a new one.
func TestSGLiveOpensWithTheSpareProcess(t *testing.T) {
	needsAllOfMacOS(t)
	b := newBarApp(t, "")
	spare := func() *sglive.Run {
		t.Helper()
		b.pump("the spare process", func() bool { return b.bar.spare.run != nil })
		return b.bar.spare.run
	}
	b.warmSGLive()
	first := spare()
	b.warmSGLive()
	if spare() != first {
		t.Error("the same settings made another process")
	}
	b.updateSGLive(func(s *settings.SGLive) { s.MaxSteps = settings.SGLiveSteps[1] })
	second := spare()
	if second == first {
		t.Error("the process has the old settings")
	}
	if runs := b.gateway.Runs(t); len(runs) != 0 {
		t.Fatalf("a spare process got its input: %+v", runs)
	}
	b.press()
	b.phase(sgliveOpen)
	if b.bar.process != second || b.bar.spare.run != nil {
		t.Error("the bar did not open with the spare process")
	}
	b.closeSGLive()
	if third := spare(); third == second {
		t.Error("the process of a closed bar is the spare one")
	}
	b.updateSGLive(func(s *settings.SGLive) { s.On = false })
	if b.bar.spare.run != nil {
		t.Error("a process waits although SGLive is off")
	}
	b.updateSGLive(func(s *settings.SGLive) { s.On = true })
	spare()
	ready := b.local
	b.local = local.NotInstalled{}
	b.modelsChanged()
	if b.bar.spare.run != nil {
		t.Error("a process waits without a speech model")
	}
	b.local = ready
	b.modelsChanged()
	spare()
	b.press()
	b.phase(sgliveOpen)
	b.quit()
	b.drain(300 * time.Millisecond) // the end of the bar asks for another one
	if b.bar.spare.with != (sgliveOpening{}) {
		t.Error("a process starts while Voxt quits")
	}
	b.noneLeft()
}

// TestSGLiveHasNoSpareWithoutPermissions: macOS could go on refusing that process.
func TestSGLiveHasNoSpareWithoutPermissions(t *testing.T) {
	needsAllOfMacOS(t)
	b := newBarApp(t, "")
	b.gateway.Allow(t, `{"accessibility": true, "screen_recording": false, "input_monitoring": true}`)
	b.warmSGLive()
	for deadline := time.Now().Add(10 * time.Second); b.gateway.Probes(t) < 2; b.drain(5 * time.Millisecond) { // one as the app opened
		if time.Now().After(deadline) {
			t.Fatal("no probe")
		}
	}
	b.drain(300 * time.Millisecond)
	if b.bar.spare.run != nil {
		t.Error("a process waits without the permissions")
	}
}

func TestSGLiveStartReadyClearsFeedback(t *testing.T) {
	b := newBarApp(t, "")
	b.press()
	if b.notice == nil {
		t.Fatal("no starting notice")
	}
	b.phase(sgliveOpen)
	if b.notice != nil {
		t.Fatalf("ready: notice %+v", b.notice)
	}
	b.quit()
	b.noneLeft()
}

func TestSGLiveStartFailureClearsFeedback(t *testing.T) {
	b := newBarApp(t, sglivetest.ModeExits)
	b.openSGLive(true)
	if n := b.cachedNotice(); n == nil || n.Text != "SGLive is starting…" {
		t.Fatalf("start: %+v", n)
	}
	b.phase(sgliveFailed)
	if n := b.cachedNotice(); n == nil || !strings.Contains(n.Text, "could not start") {
		t.Fatalf("failure: notice %+v", n)
	}
	b.noneLeft()
}

func TestSGLiveStartTimeoutClearsFeedback(t *testing.T) {
	locale := i18n.Locale()
	t.Cleanup(func() { i18n.SetLocale(locale) })
	b := newBarApp(t, sglivetest.ModeSilent)
	previous := gatewayInApp
	gatewayInApp = func() (sglive.Gateway, bool) {
		return sglive.Gateway{Program: b.gateway.Program, ReadyWait: 100 * time.Millisecond}, true
	}
	t.Cleanup(func() { gatewayInApp = previous })
	b.openSGLive(true)
	if n := b.cachedNotice(); n == nil || n.Text != "SGLive is starting…" {
		t.Fatalf("start: %+v", n)
	}
	b.phase(sgliveFailed)
	if n := b.cachedNotice(); n == nil || n.Text != "SGLive took too long to start. Try again." {
		t.Fatalf("timeout: notice %+v", n)
	}
	b.setAppLanguage("zh-Hans")
	b.pump("Chinese", func() bool { return i18n.Locale() == "zh-Hans" })
	if n := b.cachedNotice(); n == nil || n.Text != "SGLive 启动时间过长，请重试" || b.sglivePageModel().Problem != n.Text || b.sgliveSettingsModel().Problem != n.Text {
		t.Fatalf("timeout after changing language: %+v", n)
	}
	b.noneLeft()
}

func TestSGLiveLanguageChange(t *testing.T) {
	previous := i18n.Locale()
	t.Cleanup(func() { i18n.SetLocale(previous) })
	english := func(s *settings.Settings) { s.General.Language = "en" }
	t.Run("starting", func(t *testing.T) {
		b := newBarApp(t, sglivetest.ModeSilent, english)
		b.openSGLive(false)
		if b.notice == nil {
			t.Fatal("no starting notice")
		}
		seq := b.noticeSeq
		if n := buildSessionNoticeViewState(i18n.NewTranslator("zh-Hans"), *b.notice); n.Text != "SGLive 正在启动" {
			t.Errorf("starting notice with an explicit translator: %+v", n)
		}
		b.setAppLanguage("zh-Hans")
		b.pump("Chinese", func() bool { return i18n.Locale() == "zh-Hans" })
		if n := b.cachedNotice(); n == nil || n.Text != "SGLive 正在启动" || b.noticeSeq != seq {
			t.Fatalf("starting notice after changing language: %+v", n)
		}
		b.showNotice(sessionNotice{text: "Draft saved", info: true})
		b.setAppLanguage("en")
		b.pump("English", func() bool { return i18n.Locale() == "en" })
		b.closeSGLive()
		if n := b.notice; n == nil || n.text != "Draft saved" {
			t.Fatalf("replaced another notice: %+v", n)
		}
	})
	t.Run("stopped", func(t *testing.T) {
		b := newBarApp(t, "", english)
		b.openSGLive(false)
		b.phase(sgliveOpen)
		timers := new(fakeTimers).install(b.app)
		b.gateway.Crash(t, b.run(1))
		b.phase(sgliveFailed)
		timers.advance(noticeTime)
		if b.notice == nil {
			t.Fatal("restart notice expired early")
		}
		notice := *b.notice
		b.setAppLanguage("zh-Hans")
		b.pump("Chinese", func() bool { return i18n.Locale() == "zh-Hans" })
		want := i18n.T("SGLive ended unexpectedly. What it was doing may be half done.")
		if n := buildSessionNoticeViewState(i18n.CurrentTranslator(), notice); n.Text != want {
			t.Errorf("original notice after changing language: %+v", n)
		}
		if n := b.cachedNotice(); n == nil || n.Text != want || b.sgliveSettingsModel().Problem != want || b.sglivePageModel().Problem != want {
			t.Fatalf("notice %+v, problem %q, want %q", n, b.sgliveNow().Problem, want)
		}
		// The test app knows both widths, as when both translations have been measured.
		width, _, _ := b.overlaySize(ovNotice)
		b.pump("translated notice width", func() bool { return b.ov.w == width })
		timers.advance(noticeTime)
		b.setAppLanguage("en")
		b.pump("English", func() bool { return i18n.Locale() == "en" })
		if problem := b.sglivePageModel().Problem; b.notice != nil || !strings.Contains(problem, "ended unexpectedly") || b.sgliveSettingsModel().Problem != problem {
			t.Fatalf("after expiry: notice %+v, problem %q", b.notice, b.sgliveNow().Problem)
		}
	})
}

func TestSGLiveStartFeedbackBilingual(t *testing.T) {
	previous := i18n.Locale()
	t.Cleanup(func() { i18n.SetLocale(previous) })
	for locale, want := range map[string]string{
		"en":      "SGLive is starting…",
		"zh-Hans": "SGLive 正在启动",
	} {
		t.Run(locale, func(t *testing.T) {
			b := newBarApp(t, "")
			i18n.SetLocale(locale)
			b.press()
			if n := b.cachedNotice(); n == nil || n.Text != want {
				t.Fatalf("%s: notice %+v, want %q", locale, n, want)
			}
			b.closeSGLive()
			b.quit()
		})
	}
}

// TestSGLiveStartOverlayScreenshots renders the real bar overlay, rather than a
// settings-page fixture, so the startup notice itself can be checked visually.
func TestSGLiveStartOverlayScreenshots(t *testing.T) {
	previous := i18n.Locale()
	t.Cleanup(func() { i18n.SetLocale(previous) })
	output := os.Getenv("VOXTNEW_START_SHOTS")
	for _, test := range []struct {
		locale string
		want   string
	}{
		{locale: "en", want: "SGLive is starting…"},
		{locale: "zh-Hans", want: "SGLive 正在启动"},
	} {
		t.Run(test.locale, func(t *testing.T) {
			b := newBarApp(t, "")
			i18n.SetLocale(test.locale)
			b.press()
			b.pump("the start", func() bool { return b.sgliveNow().Phase == sgliveStarting })
			if b.overlayModeNow() != ovNotice {
				t.Fatalf("starting notice is not on the overlay: %s", b.overlayModeNow())
			}

			tester := hudTester(b.overlayView, b.ov.frame.Width, b.ov.frame.Height)
			tester.SetLocale(test.locale)
			tester.SetFontSmoothing(hudSmoothing)
			frames(tester)
			if !tester.HasText(test.want) {
				t.Fatalf("overlay does not show %q; texts %q", test.want, tester.Texts())
			}
			if output != "" {
				if err := os.MkdirAll(output, 0o755); err != nil {
					t.Fatal(err)
				}
				path := filepath.Join(output, test.locale+"-sglive-starting-overlay.png")
				file, err := os.Create(path)
				if err != nil {
					t.Fatal(err)
				}
				encodeErr := png.Encode(file, tester.Image())
				closeErr := file.Close()
				if encodeErr != nil {
					t.Fatal(encodeErr)
				}
				if closeErr != nil {
					t.Fatal(closeErr)
				}
			}
			b.closeSGLive()
			b.quit()
		})
	}
}

// TestSGLiveStartSounds locks what Chenyang decided: one sound at the very press of
// the shortcut, before the gateway runs, and another one once SGLive has started.
// Please do not change it without Chenyang's permission.
func TestSGLiveStartSounds(t *testing.T) {
	type played struct {
		name  string
		phase sglivePhase
		runs  int
	}
	start := func(t *testing.T, mode string, mic bool, set func(*settings.Settings)) (*barApp, *[]played) {
		b := newBarApp(t, mode)
		useTestSounds(t, b.app)
		b.updateSettings(set)
		heard := new([]played)
		b.playSound = func(s sounds.Target) {
			*heard = append(*heard, played{s.Name, b.bar.view.Phase, len(b.gateway.Runs(t))})
		}
		if mic {
			b.press()
		} else {
			b.openSGLive(false)
		}
		return b, heard
	}
	keep := func(*settings.Settings) {}
	press, ready := played{"pebble", sgliveClosed, 0}, played{"soft-vibes-start", sgliveOpen, 1}

	t.Run("press and ready", func(t *testing.T) {
		b, heard := start(t, "", true, keep)
		// No event of the app has run since the press.
		if !slices.Equal(*heard, []played{press}) {
			t.Fatalf("at the press: %+v", *heard)
		}
		b.press() // an impatient second press
		b.pump("the microphone", func() bool { return b.sgliveNow().Mic })
		// The bar says so when the sound plays, once the microphone is open.
		b.said(`{"started":true}`, 1)
		if said := b.gateway.Said(t); slices.Index(said, `{"mic":true}`) > slices.Index(said, `{"started":true}`) {
			t.Fatalf("%q", said)
		}
		if want := []played{press, ready}; !slices.Equal(*heard, want) {
			t.Fatalf("started: %+v, want %+v", *heard, want)
		}
		b.quit()
	})
	t.Run("without the microphone", func(t *testing.T) {
		b, heard := start(t, "", false, keep)
		b.phase(sgliveOpen)
		b.said(`{"started":true}`, 1)
		if want := []played{press, ready}; !slices.Equal(*heard, want) {
			t.Fatalf("%+v, want %+v", *heard, want)
		}
		b.quit()
	})
	t.Run("failed start", func(t *testing.T) {
		b, heard := start(t, sglivetest.ModeExits, true, keep)
		b.phase(sgliveFailed)
		if !slices.Equal(*heard, []played{press}) {
			t.Fatalf("%+v", *heard)
		}
	})
	t.Run("microphone does not open", func(t *testing.T) {
		b, heard := start(t, sglivetest.ModeDeaf, true, keep)
		b.said(`{"mic":true}`, 1)
		b.pump("the answer", func() bool { return !b.bar.wantMic })
		b.said(`{"started":true}`, 0)
		if !slices.Equal(*heard, []played{press}) {
			t.Fatalf("%+v", *heard)
		}
		b.quit()
	})
	t.Run("never the same sound twice", func(t *testing.T) {
		b, heard := start(t, "", true, func(s *settings.Settings) {
			s.Audio.StartSound, s.Audio.StopSound = "soft-vibes-start", "soft-wood-start"
		})
		b.pump("the microphone", func() bool { return b.sgliveNow().Mic })
		if got := *heard; len(got) != 2 || got[0].name != "soft-vibes-start" || got[1].name != "soft-kalimba-start" {
			t.Fatalf("%+v", got)
		}
		b.quit()
	})
	for name, off := range map[string]func(*settings.Settings){
		"sounds off":     func(s *settings.Settings) { s.Audio.Sounds = false },
		"no start sound": func(s *settings.Settings) { s.Audio.StartSound = sounds.None },
	} {
		t.Run(name, func(t *testing.T) {
			b, heard := start(t, "", true, off)
			b.pump("the microphone", func() bool { return b.sgliveNow().Mic })
			if len(*heard) != 0 {
				t.Fatalf("%+v", *heard)
			}
			b.quit()
		})
	}
}

// TestSGLiveStartNoticeIsWide locks the width that Chenyang chose: the default one
// of the box of a recording.
func TestSGLiveStartNoticeIsWide(t *testing.T) {
	b := newBarApp(t, "")
	b.press()
	if width, _, _ := b.overlaySize(ovNotice); width != 508 {
		t.Errorf("the starting notice is %d wide", width)
	}
	b.closeSGLive()
	b.quit()
}

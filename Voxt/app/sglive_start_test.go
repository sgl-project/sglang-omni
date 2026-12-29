package main

import (
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive/sglivetest"
)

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
			if b.sgliveNow().Phase != sgliveStarting || b.notice == nil || b.notice.text != "SGLive is starting…" || b.overlayModeNow() != ovNotice {
				t.Fatalf("start: %+v, notice %+v, overlay %s", b.sgliveNow(), b.notice, b.overlayModeNow())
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
	if b.notice == nil || b.notice.text != "SGLive is starting…" {
		t.Fatalf("start: %+v", b.notice)
	}
	b.phase(sgliveFailed)
	if b.notice == nil || !strings.Contains(b.notice.text, "could not start") {
		t.Fatalf("failure: notice %+v", b.notice)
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
	if b.notice == nil || b.notice.text != "SGLive is starting…" {
		t.Fatalf("start: %+v", b.notice)
	}
	b.phase(sgliveFailed)
	if b.notice == nil || b.notice.text != "SGLive took too long to start. Try again." {
		t.Fatalf("timeout: notice %+v", b.notice)
	}
	b.setAppLanguage("zh-Hans")
	b.pump("Chinese", func() bool { return i18n.Locale() == "zh-Hans" })
	if n := b.notice; n == nil || n.text != "SGLive 启动时间过长，请重试" || b.sglivePageModel().Problem != n.text {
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
		seq := b.noticeSeq
		b.setAppLanguage("zh-Hans")
		b.pump("Chinese", func() bool { return i18n.Locale() == "zh-Hans" })
		if n := b.ov.projection.view.Notice; n == nil || n.Text != "SGLive 正在启动…" || b.noticeSeq != seq {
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
		b.setAppLanguage("zh-Hans")
		b.pump("Chinese", func() bool { return i18n.Locale() == "zh-Hans" })
		want := i18n.T("SGLive ended unexpectedly. What it was doing may be half done.")
		if n := b.ov.projection.view.Notice; n == nil || n.Text != want || b.sgliveSettingsModel().Problem != want || b.sglivePageModel().Problem != want {
			t.Fatalf("notice %+v, problem %q, want %q", n, b.sgliveNow().Problem, want)
		}
		timers.advance(noticeTime)
		b.setAppLanguage("en")
		b.pump("English", func() bool { return i18n.Locale() == "en" })
		if b.notice != nil || !strings.Contains(b.sglivePageModel().Problem, "ended unexpectedly") {
			t.Fatalf("after expiry: notice %+v, problem %q", b.notice, b.sgliveNow().Problem)
		}
	})
}

func TestSGLiveStartFeedbackBilingual(t *testing.T) {
	previous := i18n.Locale()
	t.Cleanup(func() { i18n.SetLocale(previous) })
	for locale, want := range map[string]string{
		"en":      "SGLive is starting…",
		"zh-Hans": "SGLive 正在启动…",
	} {
		t.Run(locale, func(t *testing.T) {
			b := newBarApp(t, "")
			i18n.SetLocale(locale)
			b.press()
			if b.notice == nil || b.notice.text != want {
				t.Fatalf("%s: notice %+v, want %q", locale, b.notice, want)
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
		{locale: "zh-Hans", want: "SGLive 正在启动…"},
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

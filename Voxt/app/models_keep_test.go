package main

import (
	"context"
	"os"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni/omnitest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestKeepIdle: Automatic keeps the speech servers' own idle time; the
// other choices set another; "until VoxtNew quits" is never.
func TestKeepIdle(t *testing.T) {
	for _, c := range []struct {
		v    string
		idle time.Duration
	}{
		{settings.KeepAuto, 10 * time.Minute},
		{"unknown", 10 * time.Minute},
		{settings.Keep5Min, 5 * time.Minute},
		{settings.Keep15Min, 15 * time.Minute},
		{settings.Keep30Min, 30 * time.Minute},
		{settings.Keep1Hour, time.Hour},
		{settings.KeepUntilQuit, -1},
	} {
		if got := keepIdle(settings.Models{KeepLoaded: c.v}); got != c.idle {
			t.Errorf("%q: %v, want %v", c.v, got, c.idle)
		}
	}
	if len(keepLabelsFor(i18n.CurrentTranslator())) != len(settings.KeepChoices) {
		t.Errorf("%d labels for %d choices", len(keepLabelsFor(i18n.CurrentTranslator())), len(settings.KeepChoices))
	}
}

// TestKeepLoadedRow: Models's select shows the choice and saves
// another; a choice made elsewhere shows too.
func TestKeepLoadedRow(t *testing.T) {
	a, _, tt := newTestApp(t)
	readyModels(a) // the features' menus then name the model
	a.navigate(modelsPath)
	scrollSettingsToText(tt, "Keep speech models loaded")
	if !hasExact(tt, "Keep speech models loaded") || !hasExact(tt, "Automatic") {
		t.Fatalf("no row: %q", tt.Texts())
	}
	if runtime.GOOS == "windows" {
		// The last option can fall below the fold at Windows font metrics.
		clickControl(t, tt, "Keep speech models loaded")
		tt.Key(0, ui.KeyEnd)
		frames(tt)
		tt.Key(0, ui.KeyEnter)
		frames(tt)
	} else {
		chooseOption(t, tt, "Keep speech models loaded", "Until Voxt quits")
	}
	if got := a.settings.Get().Models.KeepLoaded; got != settings.KeepUntilQuit {
		t.Errorf("saved %q", got)
	}
	if !hasExact(tt, "Until Voxt quits") || hasExact(tt, "Automatic") {
		t.Errorf("after the choice: %q", tt.Texts())
	}
	a.updateSettings(func(s *settings.Settings) { s.Models.KeepLoaded = settings.Keep1Hour })
	if !hasExact(tt, "1 hour") {
		t.Errorf("a choice made elsewhere: %q", tt.Texts())
	}
}

// TestKeepLoadedLive: the speech servers start with the saved choice, a
// change reaches the running ones at once, and with "until VoxtNew quits"
// another app's memory request (unloadIdleModel, as the family's
// TopicMemory and Reserve call it) still unloads the idle models, whose
// entries said idle since when.
func TestKeepLoadedLive(t *testing.T) {
	fakeOmni(t, omnitest.Opts{})
	events := omniEvents(t)
	a, _, _ := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) { s.Models.KeepLoaded = settings.KeepUntilQuit })
	seedModels(t, a, models.ASRFast, models.VADSilero)

	if _, _, err := a.local.ASR(context.Background(), models.ASRFast); err != nil { // warms the servers
		t.Fatal(err)
	}
	if d := a.omniRT.IdleTimeout(); d != -1 {
		t.Errorf("the speech runtime started with %v", d)
	}
	a.waitIdle(t, events, models.ASRFast, models.VADSilero)

	// A change reaches the servers (at once: the test app applies
	// settings in the caller), and back.
	for _, c := range []struct {
		keep string
		idle time.Duration
	}{
		{settings.Keep30Min, 30 * time.Minute},
		{settings.KeepAuto, omni.DefaultIdleTimeout},
		{settings.KeepUntilQuit, -1},
	} {
		a.updateSettings(func(s *settings.Settings) { s.Models.KeepLoaded = c.keep })
		if got := a.omniRT.IdleTimeout(); got != c.idle {
			t.Errorf("%s: %v, want %v", keepLabelFor(i18n.CurrentTranslator(), c.keep), got, c.idle)
		}
	}
	// Still loaded, and idle: at once, or at the end of a warm's lease
	// that came after its server's launch said it idle (omni's Warm: the
	// launch reports before the warm leases and lets go).
	a.waitIdle(t, events, models.ASRFast, models.VADSilero)

	// The family's memory request wins over the setting.
	a.unloadIdleModel(models.ASRFast)
	waitUnloaded(t, events, models.ASRFast)
	if _, ok := a.loadedModel(t, models.ASRFast); ok {
		t.Errorf("%s is still in the file after its unload", models.ASRFast)
	}
	if _, ok := a.loadedModel(t, models.VADSilero); !ok {
		t.Error("Silero went too")
	}
}

// TestKeepResident (#6886): the row is off until the user turns it on, and
// the runtime's servers then start with --keep-weights-resident.
func TestKeepResident(t *testing.T) {
	for _, on := range []bool{false, true} {
		t.Run(strconv.FormatBool(on), func(t *testing.T) {
			log := fakeOmni(t, omnitest.Opts{})
			events := omniEvents(t)
			a, _, tt := newTestApp(t)
			if a.settings.Get().Models.KeepResident {
				t.Fatal("on by default")
			}
			seedModels(t, a, models.ASRFast, models.VADSilero)
			if on {
				a.navigate(modelsPath)
				scrollSettingsToText(tt, "Stay fast when memory is short")
				clickSwitch(t, tt, "Stay fast when memory is short")
				if !a.settings.Get().Models.KeepResident {
					t.Fatal("the switch did not save")
				}
			}
			if _, _, err := a.local.ASR(context.Background(), models.ASRFast); err != nil { // warms the servers
				t.Fatal(err)
			}
			a.waitIdle(t, events, models.ASRFast, models.VADSilero)
			for _, launch := range omnitest.Of(omnitest.Records(log), "launch") {
				args := strings.Join(launch.Args, " ")
				wantsFlag := on && strings.Contains(args, "--model-kind qwen3_asr")
				if got := strings.Contains(args, "--keep-weights-resident on"); got != wantsFlag {
					t.Errorf("launched with the flag: %t, want %t (%q)", got, wantsFlag, args)
				}
			}
		})
	}
}

// TestKeepLoadedManualTestDoc keeps the tooltip check separate from the
// manual family-unload check that follows it.
func TestKeepLoadedManualTestDoc(t *testing.T) {
	doc, err := os.ReadFile("docs/manual-test.md")
	if err != nil {
		t.Fatal(err)
	}
	text := string(doc)
	if !strings.Contains(text, "ⓘ 说明立即开始、继续占用内存，“自动”在闲置 10 分钟后卸载。") {
		t.Error("manual test 7.5a does not describe the actual Keep models loaded tooltip")
	}
	if strings.Contains(text, "使用这个模型库的其他 app 仍可请 Voxt 释放内存") {
		t.Error("manual test 7.5a assigns the family-unload behavior to the tooltip")
	}
}

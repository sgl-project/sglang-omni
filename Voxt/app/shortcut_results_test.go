package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// A fresh app shares only the local results file with the previous run.
func TestShortcutResults(t *testing.T) {
	home := t.TempDir()
	start := func() *app {
		t.Helper()
		a, fs, tt := newTestApp(t)
		a.dataHome = home
		a.hotkeys = proto.HotkeyStatus{Installed: true, Accessibility: true}
		fs.handlers[proto.MethodHotkeyConfigure] = func(json.RawMessage) (any, error) {
			return proto.HotkeyStatus{Installed: true, Accessibility: true}, nil
		}
		a.updateSettings(func(s *settings.Settings) {
			s.Features.Transcribe.Hotkeys = []settings.Hotkey{{Keys: "RightOption", Trigger: settings.TriggerTap}, {Keys: "Fn", Trigger: settings.TriggerLong}}
			s.Features.Translate.Hotkeys = []settings.Hotkey{{Keys: "RightOption+Shift", Trigger: settings.TriggerDouble}}
		})
		a.loadShortcutResults()
		a.navigate("/settings/shortcuts")
		frames(tt)
		return a
	}
	check := func(a *app, retest int, want ...probeResult) {
		t.Helper()
		model := a.shortcutsSettingsModel()
		if model.Retest != retest || len(model.Rows) < len(want) {
			t.Fatalf("got %d to retest in %d rows, want %d to retest", model.Retest, len(model.Rows), retest)
		}
		for i, result := range want {
			key := model.Rows[i].Key
			if key.LastTest != result {
				t.Errorf("%s: got %q, want %q", key.ID, key.LastTest, result)
			}
		}
	}
	fire := func(a *app, id, phase, behavior string) {
		t.Helper()
		p := a.keyRec.probe
		if p == nil || !p.ready || p.current() == nil || p.current().binding.ID != id {
			t.Fatalf("expected active step %s, got %+v", id, p)
		}
		a.hotkeyFired(proto.HotkeyEventParams{Binding: p.prefix() + id, Phase: phase, Behavior: behavior, Generation: a.hotkeyGen})
	}

	a := start()
	check(a, 0, "", "", "")
	a.testKeys("")
	fire(a, "transcribe/0", proto.PhaseTrigger, proto.BehaviorTap)
	a.advanceProbe()
	a.advanceProbe() // Skip Fn without pressing anything.
	p := a.keyRec.probe
	p.observed = "private-observation"
	a.troubleshootShortcut()
	if p.diagnosis == nil {
		t.Fatal("missing diagnosis")
	}
	p.diagnosis.apps = "private-listener"
	a.stopKeys()
	data, err := os.ReadFile(filepath.Join(home, "shortcut-tests.json"))
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(data, []byte("private-")) {
		t.Fatal("saved the observed keys or listener names")
	}

	a = start()
	check(a, 2, probePassed, probeSkipped, probeUnmatched, "")
	a.testKeys(retestID)
	p = a.keyRec.probe
	if p == nil || p.viewState().Title != "Retest pending shortcuts" || len(p.steps) != 2 || p.steps[0].binding.ID != "transcribe/1" || p.steps[1].binding.ID != "translate/0" {
		t.Fatalf("expected only skipped and unmatched steps: %+v", p)
	}
	fire(a, "transcribe/1", proto.PhaseDown, proto.BehaviorLongPress)
	fire(a, "transcribe/1", proto.PhaseUp, proto.BehaviorLongPress)
	a.stopKeys()

	a = start()
	check(a, 1, probePassed, probePassed, probeUnmatched)
	a.setShortcutTrigger("transcribe/0", triggerIndex(settings.TriggerDouble))
	check(a, 1, "", probePassed, probeUnmatched)
}

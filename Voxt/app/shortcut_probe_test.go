package main

import (
	"encoding/json"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestShortcutProbe(t *testing.T) {
	a, fs, tt := newTestApp(t)
	var configured proto.HotkeyConfigureParams
	var advance func()
	var scheduledCheck bool
	a.laterHook = func(d time.Duration, f func()) {
		if d == 6*time.Second {
			scheduledCheck = true
		}
		if d == probeAdvance {
			advance = f
		}
	}
	a.hotkeys = proto.HotkeyStatus{Installed: true, Accessibility: true}
	fs.handlers[proto.MethodHotkeyConfigure] = func(raw json.RawMessage) (any, error) {
		configured = proto.HotkeyConfigureParams{}
		if err := json.Unmarshal(raw, &configured); err != nil {
			t.Fatal(err)
		}
		return proto.HotkeyStatus{Installed: true, Accessibility: true}, nil
	}
	a.updateSettings(func(s *settings.Settings) {
		f := &s.Features
		f.Transcribe.Hotkeys = []settings.Hotkey{{Keys: "RightOption", Trigger: settings.TriggerTap}, {Keys: "Fn", Trigger: settings.TriggerLong}}
		f.Translate.Hotkeys = []settings.Hotkey{{Keys: "RightOption+Shift", Trigger: settings.TriggerDouble}}
		f.Rewrite.Hotkeys, f.Meeting.Hotkeys = nil, nil
		f.TasksOn, f.SGLive.On, f.SessionsOn = false, false, false
		f.PasteLast = settings.Hotkey{}
	})
	tt.SetSize(windowWidth, 1800)
	a.navigate("/settings/shortcuts")
	step := func(id string) *shortcutProbe {
		t.Helper()
		frames(tt)
		p := a.keyRec.probe
		if p == nil || !p.ready || p.current() == nil || p.current().binding.ID != id {
			t.Fatalf("expected %s, got %+v", id, p)
		}
		if configured.Active != (id == "cancel") {
			t.Fatalf("unexpected active state for %s", id)
		}
		for _, b := range configured.Bindings {
			if !strings.HasPrefix(b.ID, p.prefix()) {
				t.Fatalf("live binding during test: %q", b.ID)
			}
		}
		return p
	}
	event := func(id, phase, behavior string) proto.HotkeyEventParams {
		return proto.HotkeyEventParams{Binding: a.keyRec.probe.prefix() + id, Phase: phase, Behavior: behavior, Generation: configured.Generation, Front: selfFront()}
	}
	closed := func() {
		t.Helper()
		if a.keyRec.ID != "" || a.keyRec.probe != nil || configured.Active || len(configured.Bindings) == 0 || configured.Bindings[0].ID != "transcribe/0" {
			t.Fatal("normal shortcuts did not return")
		}
		if a.sess.ID != "" || slices.Contains(fs.methods(), proto.MethodCaptureStart) {
			t.Fatal("testing a shortcut started recording")
		}
	}

	// Keep exercising the test flow with the fake Mac helper on Linux.
	openTest := func(label, id string) {
		t.Helper()
		if shortcutTestsAvailable {
			clickControl(t, tt, label)
			return
		}
		frames(tt)
		if slices.Contains(tt.AccessLabels(), label) {
			t.Fatalf("unexpected Mac-only control %q", label)
		}
		a.testKeys(id)
	}
	// Window-only feedback cannot establish that the global binding worked.
	openTest("Test Transcribe "+chordLabel("RightOption"), "transcribe/0")
	p := step("transcribe/0")
	if scheduledCheck || p.diagnosis != nil || !hasExact(tt, "Troubleshoot") {
		t.Fatal("diagnostics must wait for a click")
	}
	clickControl(t, tt, "Troubleshoot")
	if p.diagnosis == nil || p.diagnosis.checking || !hasExact(tt, "Listening, but no key reached Voxt") {
		t.Fatalf("no-key advice: %+v", p.viewState())
	}
	p.diagnosis.apps = "Other Input"
	frames(tt)
	if !strings.Contains(p.viewState().Advice, "Other Input") || !hasExact(tt, p.viewState().Advice) {
		t.Fatal("candidate not shown")
	}
	clickControl(t, tt, "Retry this step")
	step("transcribe/0")
	if p.diagnosis != nil || p.index != 0 {
		t.Fatal("did not reset this step")
	}
	p.observe(-1, 0x80040)
	p.observe(-1, 0)
	if p.observed != chordLabel("RightOption") || p.received {
		t.Fatalf("local press and release: %+v", p)
	}
	clickControl(t, tt, "Troubleshoot")
	if !hasExact(tt, "The window received a key, but Voxt did not match it") || !strings.Contains(p.viewState().Advice, p.current().keys) {
		t.Fatal("missing advice for a local key")
	}
	a.hotkeyFired(event("note", "trigger", "tap"))
	frames(tt)
	if !hasExact(tt, "Another shortcut matched") || !strings.Contains(p.viewState().Advice, p.observed) {
		t.Fatal("diagnosis did not follow input")
	}
	if p.observed != chordLabel("RightCommand") || p.other == "" || p.received {
		t.Fatalf("different shortcut: %+v", p)
	}
	tap := event("transcribe/0", "trigger", "tap")
	stale := tap
	stale.Generation--
	a.hotkeyFired(stale)
	if p.received {
		t.Fatal("stale generation matched")
	}
	a.hotkeyFired(tap)
	frames(tt)
	if p.diagnosis != nil || !p.received || !p.current().passed || advance != nil || !hasExact(tt, p.viewState().Status) {
		t.Fatal("a single test must wait for Done after a match")
	}
	clickControl(t, tt, "Done")
	a.hotkeyFired(tap)
	closed()

	// A full pass automatically advances only after the right gesture.
	openTest("Test all shortcuts", "")
	p = step("transcribe/0")
	a.hotkeyFired(tap)
	if p.received {
		t.Fatal("a closed test supplied the next result")
	}
	a.hotkeyFired(event("transcribe/0", "trigger", "tap"))
	if advance == nil {
		t.Fatal("no advance after tap")
	}
	afterTap := advance
	afterTap()
	step("transcribe/1")
	afterTap()
	a.hotkeys.Installed = false
	clickControl(t, tt, "Troubleshoot")
	if !hasExact(tt, "Shortcut listener not ready") {
		t.Fatal(p.viewState())
	}
	a.hotkeys.Installed = true
	clickControl(t, tt, "Retry this step")
	step("transcribe/1")
	if p.index != 1 || !p.steps[0].passed || p.diagnosis != nil {
		t.Fatal("retry lost progress")
	}
	up := event("transcribe/1", "up", "longPress")
	a.hotkeyFired(up)
	if p.received || p.index != 1 {
		t.Fatal("advanced on release alone or a repeated timer")
	}
	a.hotkeyFired(event("transcribe/1", "down", "longPress"))
	frames(tt)
	if !p.down || p.received || !hasExact(tt, p.viewState().Status) {
		t.Fatal("long press must wait for release")
	}
	clickControl(t, tt, "Troubleshoot")
	if !hasExact(tt, "Press detected, waiting for release") {
		t.Fatal(p.viewState())
	}
	a.hotkeyFired(up)
	advance()
	step("translate/0")
	a.hotkeyFired(event("translate/0", "trigger", "tap"))
	if p.received {
		t.Fatal("a tap passed the double-tap test")
	}
	a.hotkeyFired(event("translate/0", "trigger", "doubleTap"))
	advance()
	step("note")
	clickControl(t, tt, "Troubleshoot")
	clickControl(t, tt, "Skip this shortcut")
	if p.diagnosis != nil {
		t.Fatal("diagnosis leaked into next step")
	}
	step("cancel")
	cancel := event("cancel", "trigger", "tap")
	if configured.Cancel == nil || configured.Cancel.ID != cancel.Binding {
		t.Fatal("cancel is not isolated")
	}
	a.hotkeyFired(cancel)
	advance()
	frames(tt)
	summary := p.viewState()
	if !summary.Finished || len(summary.Results) != 5 || !hasExact(tt, summary.Title) {
		t.Fatalf("expected summary: %+v", p)
	}
	for i, s := range summary.Results {
		if s.Passed != (i != 3) {
			t.Errorf("step %d: %+v", i, s)
		}
	}
	if summary.Pending != 1 || !hasExact(tt, "Retest pending (1)") || !summary.Results[3].Unmatched {
		t.Fatal("missing retest option")
	}
	clickControl(t, tt, "Start over")
	step("transcribe/0")
	for _, s := range p.steps {
		if s.passed {
			t.Fatal("a previous result survived Start over")
		}
	}
	a.navigate("/settings/general")
	frames(tt)
	a.hotkeyFired(cancel)
	closed()
}

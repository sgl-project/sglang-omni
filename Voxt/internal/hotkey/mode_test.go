package hotkey

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// TestRouteSwitch: while a session that can switch records, another
// voice feature's tap, double tap or long press switches it to that
// feature; its own, the one it started with, or Transcribe's, stops it; the release of the long press that
// started the session still stops it. While its speech is recognised a
// tap still switches. With Strict shortcuts on, or for a session whose
// feature stays (current ""), the old rules hold.
func TestRouteSwitch(t *testing.T) {
	ev := func(binding, phase string) proto.HotkeyEventParams {
		return proto.HotkeyEventParams{Binding: binding, Phase: phase}
	}
	stop := Decision{Action: Stop}
	for _, tc := range []struct {
		name         string
		e            proto.HotkeyEventParams
		phase        Phase
		hold, strict string
		current      string
		start        string
		want         Decision
	}{
		{"own tap stops", ev("transcribe/0", proto.PhaseTrigger), Recording, "", "", Transcribe, Transcribe, stop},
		{"other tap switches", ev("translate/0", proto.PhaseTrigger), Recording, "", "", Transcribe, Transcribe, Decision{Action: Switch, Feature: Translate}},
		{"other double tap switches", ev("rewrite/1", proto.PhaseTrigger), Recording, "", "", Transcribe, Transcribe, Decision{Action: Switch, Feature: Rewrite}},
		{"other long press switches", ev("rewrite/2", proto.PhaseDown), Recording, "transcribe/2", "", Transcribe, Transcribe, Decision{Action: Switch, Feature: Rewrite}},
		{"other release does nothing", ev("rewrite/2", proto.PhaseUp), Recording, "transcribe/2", "", Rewrite, Transcribe, Decision{}},
		{"the hold's release stops after a switch", ev("transcribe/2", proto.PhaseUp), Recording, "transcribe/2", "", Rewrite, Transcribe, stop},
		{"the third feature switches", ev("rewrite/0", proto.PhaseTrigger), Recording, "", "", Translate, Transcribe, Decision{Action: Switch, Feature: Rewrite}},
		{"Transcribe's tap ends a translation", ev("transcribe/0", proto.PhaseTrigger), Recording, "", "", Translate, Translate, stop},
		{"Transcribe's tap ends a Rewrite", ev("transcribe/0", proto.PhaseTrigger), Recording, "", "", Rewrite, Rewrite, stop},
		{"busy Transcribe tap waits", ev("transcribe/0", proto.PhaseTrigger), Busy, "", "", Translate, Translate, Decision{}},
		{"the start feature's tap stops after a switch", ev("transcribe/0", proto.PhaseTrigger), Recording, "", "", Translate, Transcribe, stop},
		{"the start feature's long press stops after a switch", ev("transcribe/2", proto.PhaseDown), Recording, "", "", Rewrite, Transcribe, stop},
		{"the new feature's tap stops", ev("translate/0", proto.PhaseTrigger), Recording, "", "", Translate, Transcribe, stop},
		{"busy start tap waits", ev("transcribe/0", proto.PhaseTrigger), Busy, "", "", Translate, Transcribe, Decision{}},
		{"strict ignores", ev("translate/0", proto.PhaseTrigger), Recording, "", Transcribe, Transcribe, Transcribe, Decision{}},
		{"a note's feature stays", ev("translate/0", proto.PhaseTrigger), Recording, "", "", "", "", stop},
		{"note binding stops", ev(Note, proto.PhaseTrigger), Recording, "", "", Transcribe, Transcribe, stop},
		{"busy tap switches", ev("translate/0", proto.PhaseTrigger), Busy, "", "", Transcribe, Transcribe, Decision{Action: Switch, Feature: Translate}},
		{"busy own tap waits", ev("transcribe/0", proto.PhaseTrigger), Busy, "", "", Transcribe, Transcribe, Decision{}},
		{"busy down waits", ev("translate/2", proto.PhaseDown), Busy, "", "", Transcribe, Transcribe, Decision{}},
		{"busy strict waits", ev("translate/0", proto.PhaseTrigger), Busy, "", Transcribe, Transcribe, Transcribe, Decision{}},
		{"idle starts", ev("translate/0", proto.PhaseTrigger), Idle, "", "", Transcribe, Transcribe, Decision{Action: Start, Feature: Translate}},
	} {
		if got := Route(tc.e, tc.phase, tc.hold, tc.strict, Switching{Current: tc.current, Start: tc.start}, false); got != tc.want {
			t.Errorf("%s: %+v, want %+v", tc.name, got, tc.want)
		}
	}
}

// TestModeBindings: Tab binds with the session's generation, gives way
// to a bare Tab cancel shortcut, and its id reads back.
func TestModeBindings(t *testing.T) {
	bs := ModeBindings(7, nil)
	if len(bs) != 1 || bs[0].ID != "mode.next/7" || bs[0].Key == nil || *bs[0].Key != keyCodes["Tab"] || len(bs[0].Modifiers) != 0 {
		t.Fatalf("bindings %+v", bs)
	}
	if g, ok := ModeAction(bs[0].ID); !ok || g != 7 {
		t.Errorf("ModeAction = %d, %t", g, ok)
	}
	for _, id := range []string{"mode.next/0", "mode.next/x", "mode.next", "card.copy/7"} {
		if _, ok := ModeAction(id); ok {
			t.Errorf("ModeAction(%q) ok", id)
		}
	}
	tab := keyCodes["Tab"]
	if bs := ModeBindings(1, &proto.HotkeyBinding{Key: &tab}); len(bs) != 0 {
		t.Errorf("a Tab cancel kept %+v", bs)
	}
	if bs := ModeBindings(1, &proto.HotkeyBinding{Key: &tab, Modifiers: map[string]string{"shift": "any"}}); len(bs) != 1 {
		t.Errorf("a Shift+Tab cancel removed Tab")
	}
}

// TestNextFeature: Tab goes Transcribe → Translate → Rewrite → around,
// past the hidden ones.
func TestNextFeature(t *testing.T) {
	all := func(string) bool { return true }
	for _, tc := range []struct {
		current, want string
		shown         func(string) bool
	}{
		{Transcribe, Translate, all},
		{Translate, Rewrite, all},
		{Rewrite, Transcribe, all},
		{Transcribe, Rewrite, func(f string) bool { return f != Translate }},
		{Transcribe, "", func(f string) bool { return f == Transcribe }},
		{Note, "", all},
	} {
		if got := NextFeature(tc.current, tc.shown); got != tc.want {
			t.Errorf("NextFeature(%s) = %q, want %q", tc.current, got, tc.want)
		}
	}
}

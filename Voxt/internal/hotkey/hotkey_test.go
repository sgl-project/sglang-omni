package hotkey

import (
	"bytes"
	"encoding/json"
	"errors"
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestParse(t *testing.T) {
	for _, tc := range []struct {
		in, canon string
		code      int
		acc       string
		err       error
	}{
		{in: "Fn", canon: "Fn"},
		{in: "fn+shift", canon: "Fn+Shift"},
		{in: "Shift+Fn", canon: "Fn+Shift"},
		{in: "Fn+Control", canon: "Fn+Control"},
		{in: "RightCommand", canon: "RightCommand"},
		{in: "Right Command", canon: "RightCommand"},
		{in: "LeftShift+RightOption", canon: "RightOption+LeftShift"},
		{in: "Control+Command+V", canon: "Control+Command+V", code: 9, acc: "Control+Command+V"},
		{in: "cmd+ctrl+v", canon: "Control+Command+V", code: 9, acc: "Control+Command+V"},
		{in: "Option+Space", canon: "Option+Space", code: 49, acc: "Option+Space"},
		{in: "Command+Shift+k", canon: "Shift+Command+K", code: 40, acc: "Shift+Command+K"},
		{in: "Control+Option+Return", canon: "Control+Option+Return", code: 36, acc: "Control+Option+Enter"},
		{in: "F5", canon: "F5", code: 96},
		{in: "Fn+A", canon: "Fn+A", code: 0},
		{in: "RightCommand+Up", canon: "RightCommand+Up", code: 126},
		{in: "Mouse3", canon: "Mouse3", code: 2},
		{in: "option+mouse4", canon: "Option+Mouse4", code: 3},
		{in: "Control+Command+Mouse32", canon: "Control+Command+Mouse32", code: 31},
		{in: "Mouse1", err: ErrUnknown},
		{in: "Mouse2", err: ErrUnknown},
		{in: "Mouse33", err: ErrUnknown},
		{in: "Mouse04", err: ErrUnknown},
		{in: "Mouse4+V", err: ErrTwoKeys},
		{in: "", err: ErrEmpty},
		{in: "Hyper", err: ErrUnknown},
		{in: "Control+A+B", err: ErrTwoKeys},
		{in: "RightFn", err: ErrFnSide},
		{in: "Control++", err: ErrUnknown},
	} {
		c, err := Parse(tc.in)
		if tc.err != nil {
			if !errors.Is(err, tc.err) {
				t.Errorf("Parse(%q) = %v, want %v", tc.in, err, tc.err)
			}
			continue
		}
		if err != nil {
			t.Errorf("Parse(%q): %v", tc.in, err)
			continue
		}
		if c.String() != tc.canon {
			t.Errorf("Parse(%q) = %q, want %q", tc.in, c.String(), tc.canon)
		}
		if !c.ModifierOnly() && c.Code != tc.code {
			t.Errorf("Parse(%q) code %d, want %d", tc.in, c.Code, tc.code)
		}
		acc, ok := c.Accelerator()
		if acc != tc.acc || ok != (tc.acc != "") {
			t.Errorf("Parse(%q).Accelerator() = %q %v, want %q", tc.in, acc, ok, tc.acc)
		}
		// The canonical spelling reads back to the same chord.
		again, err := Parse(c.String())
		if err != nil || !again.Equal(c) {
			t.Errorf("round trip of %q: %v %v", tc.in, again, err)
		}
	}
}

func TestOverlaps(t *testing.T) {
	p := func(s string) Chord { c, _ := Parse(s); return c }
	for _, tc := range []struct {
		a, b string
		want bool
	}{
		{"Fn", "Fn", true},
		{"Fn", "Fn+Shift", false},
		{"Command", "RightCommand", true},
		{"LeftCommand", "RightCommand", false},
		{"Control+Command+V", "Command+Control+V", true},
		{"Control+Command+V", "Control+Command+C", false},
		{"Mouse4", "Mouse4", true},
		{"Mouse4", "Mouse5", false},
		{"Option+Mouse4", "Mouse4", false},
	} {
		if got := p(tc.a).Overlaps(p(tc.b)); got != tc.want {
			t.Errorf("%s overlaps %s = %v", tc.a, tc.b, got)
		}
	}
}

func TestBuildDefaults(t *testing.T) {
	f := settings.Defaults().Features
	plan := Build(f, []string{Transcribe})
	if len(plan.Bindings) != 4 || len(plan.Carbon) != 2 || plan.Bindings[3].ID != Task || plan.Bindings[3].Behavior != proto.BehaviorTap {
		t.Fatalf("default Vocode shortcut: %+v", plan)
	}
	f.TasksOn = false
	if off := Build(f, []string{Transcribe}); len(off.Bindings) != 3 || len(off.Carbon) != 1 || HotkeysOf(f, Sessions[0]) != nil {
		t.Fatalf("sessions are off by default: %+v", off.Bindings)
	}
	f.SessionsOn = true
	p := Build(f, []string{Transcribe})
	if len(p.Bindings) != 4 {
		t.Fatalf("bindings %+v", p.Bindings)
	}
	ropt, paste, note := p.Bindings[0], p.Bindings[1], p.Bindings[2]
	if paste.ID != PasteLast || paste.Key == nil || *paste.Key != 9 || paste.Behavior != proto.BehaviorTap || len(paste.Modifiers) != 2 ||
		paste.Modifiers[proto.ModControl] != proto.SideAny || paste.Modifiers[proto.ModOption] != proto.SideAny {
		t.Errorf("paste-last %+v", paste)
	}
	// Right Option alone: the left one is no part of it.
	if ropt.ID != "transcribe/0" || ropt.Key != nil || ropt.Modifiers[proto.ModOption] != proto.SideRight || len(ropt.Modifiers) != 1 {
		t.Errorf("right option %+v", ropt)
	}
	// The note shortcut, Voxt 1.x's right Command tapped alone, whatever
	// features are on.
	if note.ID != Note || note.Key != nil || note.Behavior != proto.BehaviorTap || note.Modifiers[proto.ModCommand] != proto.SideRight || len(note.Modifiers) != 1 {
		t.Errorf("note %+v", note)
	}
	// Of the session shortcuts only "Next session" is bound by default:
	// two keys, Option+Tab, tapped (#4005).
	if b := p.Bindings[3]; b.ID != SessionNext || b.Key == nil || b.Behavior != proto.BehaviorTap || len(b.Modifiers) != 1 ||
		b.Modifiers[proto.ModOption] != proto.SideAny {
		t.Errorf("next session %+v", b)
	}
	if len(p.Carbon) != 2 || p.Carbon[0] != (Carbon{ID: PasteLast, Accelerator: "Control+Option+V"}) {
		t.Errorf("carbon %+v", p.Carbon)
	}
	// No fn in the defaults: fn and 🌐 are left alone (Auralink's).
	cfg := p.Configure(true)
	if cfg.SwallowFn || !cfg.Active || len(cfg.Bindings) != 4 || cfg.DoubleTapMS != 0 {
		t.Errorf("configure %+v", cfg)
	}
	all := Build(f, Features)
	if len(all.Bindings) != 6 || all.Bindings[1].ID != "translate/0" || all.Bindings[2].ID != "rewrite/0" || all.Bindings[3].ID != PasteLast ||
		all.Bindings[4].ID != Note || all.Bindings[5].ID != SessionNext {
		t.Errorf("all %+v", all.Bindings)
	}
	// A session's own shortcut binds once the user gives it keys.
	f.Sessions[1] = settings.Hotkey{Keys: "F6", Trigger: settings.TriggerTap}
	if all = Build(f, Features); len(all.Bindings) != 7 || all.Bindings[5].ID != Session2 {
		t.Errorf("all %+v", all.Bindings)
	}
	if got := Build(settings.Features{}, Features).Configure(false); got.Bindings == nil || len(got.Bindings) != 0 || got.SwallowFn {
		t.Errorf("empty %+v", got)
	}
}

// TestBuildSGLive: its shortcut is a tap while it is on, and no other feature
// loses its keys to it.
func TestBuildSGLive(t *testing.T) {
	f := settings.Defaults().Features
	before := Build(f, Features).Bindings
	f.SGLive.Shortcut = settings.Hotkey{Keys: "Control+Option+S"}
	if got := Build(f, Features).Bindings; len(got) != len(before) || HotkeysOf(f, SGLive) != nil {
		t.Errorf("off: %+v", got)
	}
	f.SGLive.On = true
	got := Build(f, Features).Bindings
	if len(got) != len(before)+1 || !slices.ContainsFunc(got, func(b proto.HotkeyBinding) bool {
		return b.ID == SGLiveOpen("Control+Option+S", false) && b.Behavior == proto.BehaviorTap
	}) || len(HotkeysOf(f, SGLive)) != 1 {
		t.Errorf("on: %+v", got)
	}
	f.SGLive.Shortcut = f.Transcribe.Hotkeys[0]
	for _, b := range Build(f, Features).Bindings {
		if _, _, ok := ParseSGLiveOpen(b.ID); ok {
			t.Errorf("it took the keys of Transcribe: %+v", b)
		}
	}
}

// TestBuildLeavesOutAHiddenNotes: hiding Notes in Settings → General
// stops its shortcut, as hiding Translate stops Translate's (#4224).
func TestBuildLeavesOutAHiddenNotes(t *testing.T) {
	f := settings.Defaults().Features
	f.Hidden = []string{settings.HideNotes}
	for _, b := range Build(f, Features).Bindings {
		if b.ID == Note {
			t.Fatalf("hidden Notes still binds %+v", b)
		}
	}
}

func TestBuildSkipsBadAndDuplicates(t *testing.T) {
	f := settings.Features{Transcribe: settings.Transcribe{Feature: settings.Feature{Hotkeys: []settings.Hotkey{
		{Keys: "Fn"}, {Keys: "Hyper"}, {Keys: "Fn", Trigger: settings.TriggerTap}, {Keys: "Fn", Trigger: settings.TriggerDouble},
		{Keys: "RightCommand", Trigger: settings.TriggerLong},
	}}}}
	p := Build(f, Features)
	var ids []string
	for _, b := range p.Bindings {
		ids = append(ids, b.ID+":"+b.Behavior)
	}
	want := []string{"transcribe/0:tap", "transcribe/3:doubleTap", "transcribe/4:longPress"}
	if len(ids) != len(want) {
		t.Fatalf("ids %v", ids)
	}
	for i := range want {
		if ids[i] != want[i] {
			t.Errorf("ids %v, want %v", ids, want)
		}
	}
	if len(p.Carbon) != 0 {
		t.Errorf("carbon %+v", p.Carbon)
	}
}

// TestBuildMouseButtons: a mouse button goes to the helper as its button
// number (Mouse3, the middle button, is 2), with its modifiers and no key,
// and never to Carbon, which has no mouse buttons.
func TestBuildMouseButtons(t *testing.T) {
	f := settings.Features{
		Transcribe: settings.Transcribe{Feature: settings.Feature{Hotkeys: []settings.Hotkey{
			{Keys: "Mouse4", Trigger: settings.TriggerLong}, {Keys: "Option+Mouse3"},
		}}},
		Cancel: settings.Hotkey{Keys: "Mouse5"},
	}
	p := Build(f, Features)
	if len(p.Carbon) != 0 {
		t.Errorf("carbon %+v", p.Carbon)
	}
	// What hotkey.configure sends: the wire form is what the helper judges.
	got, _ := json.Marshal(map[string]any{"bindings": p.Bindings, "cancel": p.Cancel})
	want := `{"bindings":[{"id":"transcribe/0","modifiers":{},"button":3,"behavior":"longPress"},` +
		`{"id":"transcribe/1","modifiers":{"option":"any"},"button":2,"behavior":"tap"}],` +
		`"cancel":{"id":"cancel","modifiers":{},"button":4,"behavior":"tap"}}`
	if string(got) != want {
		t.Errorf("sent %s\nwant %s", got, want)
	}
}

// TestBuildCancel: the cancel shortcut becomes hotkey.configure's cancel
// (never a regular binding, so its keys are only taken while active);
// it can be changed, turned off, and a bare key is fine for it. A clash
// with an earlier binding drops it, as Check reports.
func TestBuildCancel(t *testing.T) {
	for _, tc := range []struct {
		name string
		keys string
		code int // -1: modifier-only; -2: no cancel in the plan
		mods map[string]string
	}{
		{"default escape", settings.DefaultCancel, 53, map[string]string{}},
		{"custom key", "Control+.", 47, map[string]string{proto.ModControl: proto.SideAny}},
		{"modifier only", "RightShift", -1, map[string]string{proto.ModShift: proto.SideRight}},
		{"clashes with the note", settings.DefaultNote, -2, nil},
		{"off", "", -2, nil},
		{"does not parse", "Hyper", -2, nil},
		{"clashes with transcribe", settings.DefaultTranscribe, -2, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := settings.Defaults().Features
			f.Cancel = settings.Hotkey{Keys: tc.keys}
			p := Build(f, Features)
			if tc.code == -2 {
				if p.Cancel != nil {
					t.Fatalf("cancel %+v, want none", p.Cancel)
				}
				return
			}
			if p.Cancel == nil {
				t.Fatal("no cancel in the plan")
			}
			c := *p.Cancel
			if c.ID != CancelID || c.Behavior != proto.BehaviorTap || len(c.Modifiers) != len(tc.mods) {
				t.Fatalf("cancel %+v", c)
			}
			for fam, side := range tc.mods {
				if c.Modifiers[fam] != side {
					t.Errorf("cancel %+v", c)
				}
			}
			if tc.code == -1 {
				if c.Key != nil {
					t.Errorf("modifier-only cancel has key %+v", c)
				}
			} else if c.Key == nil || *c.Key != tc.code {
				t.Errorf("cancel key %+v, want %d", c.Key, tc.code)
			}
			for _, b := range p.Bindings {
				if b.ID == CancelID {
					t.Error("cancel must not be a regular binding (it would fire while idle)")
				}
			}
			for _, cb := range p.Carbon {
				if cb.ID == CancelID {
					t.Error("cancel must not be a Carbon shortcut (it would take the keys while idle)")
				}
			}
			if cfg := p.Configure(true); cfg.Cancel != p.Cancel {
				t.Errorf("configure %+v", cfg)
			}
		})
	}
	// A bare key is fine for cancel (only taken while active); a system
	// shortcut still warns; the clash is reported on the cancel row.
	f := settings.Defaults().Features
	if ps := ProblemsOf(Check(f), CancelID); len(ps[0]) != 0 {
		t.Errorf("default cancel has problems: %+v", ps[0])
	}
	f.Cancel = settings.Hotkey{Keys: "Command+C"}
	if ps := ProblemsOf(Check(f), CancelID); len(ps[0]) != 1 || ps[0][0].Code != ProblemSystem {
		t.Errorf("system cancel: %+v", ps[0])
	}
	f.Cancel = settings.Hotkey{Keys: settings.DefaultTranscribe}
	if ps := ProblemsOf(Check(f), CancelID); len(ps[0]) != 1 || ps[0][0].Code != ProblemConflict || ps[0][0].Other != Transcribe {
		t.Errorf("clashing cancel: %+v", ps[0])
	}
}

func TestCardBindingsMarshalEmptyModifiers(t *testing.T) {
	for _, binding := range CardBindings(1, nil) {
		if binding.Modifiers == nil {
			t.Errorf("%s has nil modifiers", binding.ID)
		}
		raw, err := json.Marshal(binding)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Contains(raw, []byte(`"modifiers":{}`)) {
			t.Errorf("%s marshals as %s, want modifiers {}", binding.ID, raw)
		}
	}
}

// TestBuildFinish: Return is an active-only binding when the app asks for
// it during Transcribe recording. It never becomes a Carbon shortcut,
// which would take Return from other apps while idle.
func TestBuildFinish(t *testing.T) {
	p := Build(settings.Defaults().Features, []string{"finish"})
	for _, active := range []bool{false, true} {
		for range 2 { // configuring again must not add another Return
			cfg := p.Configure(active)
			var finish []proto.HotkeyBinding
			for _, b := range cfg.Bindings {
				if b.ID == "finish" {
					finish = append(finish, b)
				}
			}
			if !active {
				if len(finish) != 0 {
					t.Errorf("idle: Return is bound: %+v", finish)
				}
				continue
			}
			if len(finish) != 1 || finish[0].Key == nil || *finish[0].Key != 36 || finish[0].Behavior != proto.BehaviorTap || len(finish[0].Modifiers) != 0 {
				t.Fatalf("active: Return binding %+v", finish)
			}
		}
	}
	for _, c := range p.Carbon {
		if c.ID == "finish" {
			t.Errorf("Return became a global Carbon shortcut: %+v", c)
		}
	}
}

func TestParseID(t *testing.T) {
	for id, want := range map[string]struct {
		f  string
		i  int
		ok bool
	}{
		"transcribe/0": {"transcribe", 0, true}, "rewrite/12": {"rewrite", 12, true}, "paste-last": {PasteLast, 0, true}, "note": {Note, 0, true},
		"meeting/0": {Meeting, 0, true},
		"escape":    {}, "transcribe/x": {}, "transcribe/-1": {},
	} {
		f, i, ok := ParseID(id)
		if f != want.f || i != want.i || ok != want.ok {
			t.Errorf("ParseID(%q) = %q %d %v", id, f, i, ok)
		}
	}
}

func TestCheck(t *testing.T) {
	hk := func(keys, trig string) settings.Hotkey { return settings.Hotkey{Keys: keys, Trigger: trig} }
	f := settings.Features{
		Transcribe: settings.Transcribe{Feature: settings.Feature{Hotkeys: []settings.Hotkey{
			hk("Fn", ""), hk("Fn", settings.TriggerDouble), hk("Command+Space", ""), hk("K", ""), hk("F6", ""), hk("Bad+", ""),
			hk("Mouse4", ""),
		}}},
		Translate: settings.Translate{Feature: settings.Feature{Hotkeys: []settings.Hotkey{
			hk("Fn", settings.TriggerTap), hk("Fn", settings.TriggerLong),
		}}},
		Rewrite: settings.Rewrite{Feature: settings.Feature{Hotkeys: []settings.Hotkey{
			hk("Control+Command+V", ""),
		}}},
		PasteLast:  hk("Command+Control+V", ""),
		Task:       hk("Fn", settings.TriggerLong),
		TasksOn:    true,
		Note:       hk("Fn", settings.TriggerDouble), // always a tap: Transcribe's fn tap has it
		Cancel:     hk("Fn", ""),
		Sessions:   [4]settings.Hotkey{hk("Fn", settings.TriggerDouble)}, // a tap, as Cancel's
		SessionsOn: true,
	}
	got := map[string]Problem{}
	for _, p := range checkOn("darwin", f) {
		got[ID(p.Feature, p.Index)+" "+p.Code] = p
	}
	for key, check := range map[string]func(Problem) bool{
		"transcribe/1 duplicate": func(p Problem) bool { return p.Other == Transcribe && p.OtherIndex == 0 },
		"transcribe/2 system":    func(p Problem) bool { return p.System == SystemSpotlight },
		"transcribe/3 bareKey":   func(Problem) bool { return true },
		"transcribe/5 invalid":   func(p Problem) bool { return p.Err != nil },
		"translate/0 conflict":   func(p Problem) bool { return p.Other == Transcribe && p.OtherIndex == 0 },
		"translate/1 duplicate":  func(p Problem) bool { return p.Other == Translate && p.OtherIndex == 0 },
		"paste-last/0 conflict":  func(p Problem) bool { return p.Other == Rewrite },
		"task/0 conflict":        func(p Problem) bool { return p.Other == Translate && p.OtherIndex == 1 },
		"note/0 conflict":        func(p Problem) bool { return p.Other == Transcribe && p.OtherIndex == 0 },
		"session-1/0 conflict":   func(p Problem) bool { return p.Other == Transcribe && p.OtherIndex == 0 },
		"cancel/0 conflict":      func(p Problem) bool { return p.Other == Transcribe && p.OtherIndex == 0 },
	} {
		p, ok := got[key]
		if !ok || !check(p) {
			t.Errorf("%s: %+v (all %v)", key, p, got)
		}
		delete(got, key)
	}
	// F6 alone is fine, so is a mouse button; Translate's fn long press is its own duplicate,
	// not a conflict with Transcribe's fn tap (other trigger).
	if len(got) != 0 {
		t.Errorf("unexpected problems %v", got)
	}
	if ps := Check(settings.Defaults().Features); len(ps) != 0 {
		t.Errorf("defaults have problems: %+v", ps)
	}
}

func TestNeedsTap(t *testing.T) {
	for _, tc := range []struct {
		h    settings.Hotkey
		want bool
	}{
		{settings.Hotkey{Keys: "Fn"}, true},
		{settings.Hotkey{Keys: "RightCommand"}, true},
		{settings.Hotkey{Keys: "Control+Command+V"}, false},
		{settings.Hotkey{Keys: "Control+Command+V", Trigger: settings.TriggerDouble}, true},
		{settings.Hotkey{Keys: "RightCommand+V"}, true},
		{settings.Hotkey{Keys: "Option+Space", Trigger: settings.TriggerLong}, true},
		{settings.Hotkey{Keys: "Control+Option+Mouse4"}, true},
	} {
		if got := NeedsTap(tc.h); got != tc.want {
			t.Errorf("NeedsTap(%+v) = %v", tc.h, got)
		}
	}
}

func TestRoute(t *testing.T) {
	ev := func(binding, phase string) proto.HotkeyEventParams {
		return proto.HotkeyEventParams{Binding: binding, Phase: phase}
	}
	for _, tc := range []struct {
		name  string
		e     proto.HotkeyEventParams
		phase Phase
		hold  string
		want  Decision
	}{
		{"tap starts", ev("transcribe/0", proto.PhaseTrigger), Idle, "", Decision{Action: Start, Feature: Transcribe}},
		{"double tap starts", ev("transcribe/1", proto.PhaseTrigger), Idle, "", Decision{Action: Start, Feature: Transcribe}},
		{"long press down starts held", ev("transcribe/2", proto.PhaseDown), Idle, "", Decision{Action: Start, Feature: Transcribe, Hold: true}},
		{"up when idle", ev("transcribe/2", proto.PhaseUp), Idle, "", Decision{}},
		{"translate starts", ev("translate/0", proto.PhaseTrigger), Idle, "", Decision{Action: Start, Feature: Translate}},
		{"tap stops", ev("transcribe/0", proto.PhaseTrigger), Recording, "", Decision{Action: Stop}},
		{"another feature stops", ev("translate/0", proto.PhaseTrigger), Recording, "", Decision{Action: Stop}},
		{"release of the hold stops", ev("transcribe/2", proto.PhaseUp), Recording, "transcribe/2", Decision{Action: Stop}},
		{"other release does nothing", ev("transcribe/3", proto.PhaseUp), Recording, "transcribe/2", Decision{}},
		{"long press while recording stops", ev("transcribe/3", proto.PhaseDown), Recording, "", Decision{Action: Stop}},
		{"busy waits", ev("transcribe/0", proto.PhaseTrigger), Busy, "", Decision{}},
		{"composing starts", ev("transcribe/0", proto.PhaseTrigger), Composing, "", Decision{Action: Start, Feature: Transcribe}},
		{"composing starts held", ev("transcribe/2", proto.PhaseDown), Composing, "", Decision{Action: Start, Feature: Transcribe, Hold: true}},
		{"composing up does nothing", ev("transcribe/2", proto.PhaseUp), Composing, "", Decision{}},
		{"paste last while composing", ev(PasteLast, proto.PhaseTrigger), Composing, "", Decision{}},
		{"cancel shortcut cancels composing", ev(proto.HotkeyCancel, proto.PhaseTrigger), Composing, "", Decision{Action: Cancel}},
		{"cancel shortcut cancels recording", ev(proto.HotkeyCancel, proto.PhaseTrigger), Recording, "", Decision{Action: Cancel}},
		{"cancel shortcut cancels busy", ev(proto.HotkeyCancel, proto.PhaseTrigger), Busy, "", Decision{Action: Cancel}},
		{"cancel shortcut idle", ev(proto.HotkeyCancel, proto.PhaseTrigger), Idle, "", Decision{}},
		{"paste last", ev(PasteLast, proto.PhaseTrigger), Idle, "", Decision{Action: Paste}},
		{"paste last waits without the finish", ev(PasteLast, proto.PhaseTrigger), Recording, "", Decision{}},
		{"note starts", ev(Note, proto.PhaseTrigger), Idle, "", Decision{Action: Start, Feature: Note}},
		{"note stops", ev(Note, proto.PhaseTrigger), Recording, "", Decision{Action: Stop}},
		{"session slot switches", ev(Session2, proto.PhaseTrigger), Idle, "", Decision{Action: Start, Feature: Session2}},
		{"session slot waits while recording", ev(Session2, proto.PhaseTrigger), Recording, "", Decision{}},
		{"session slot waits while busy", ev(Session2, proto.PhaseTrigger), Busy, "", Decision{}},
		{"session slot switches while composing", ev(Session2, proto.PhaseTrigger), Composing, "", Decision{Action: Start, Feature: Session2}},
		{"session slot down does nothing", ev(Session2, proto.PhaseDown), Idle, "", Decision{}},
		{"unknown binding", ev("try/x", proto.PhaseTrigger), Idle, "", Decision{}},
	} {
		if got := Route(tc.e, tc.phase, tc.hold, "", Switching{}, false); got != tc.want {
			t.Errorf("%s: %+v, want %+v", tc.name, got, tc.want)
		}
	}
}

// TestRouteFinish: Return stops only a recording, whether Voxt's own
// dictation card or another app is in front. Idle and busy sessions leave
// the key alone.
func TestRouteFinish(t *testing.T) {
	voxt := proto.App{PID: 1, BundleID: "dev.hehehai.voxtnew", Name: "Voxt"}
	other := proto.App{PID: 2, BundleID: "com.apple.TextEdit", Name: "TextEdit"}
	for _, front := range []proto.App{voxt, other} {
		for _, tc := range []struct {
			phase  Phase
			finish bool
			want   Decision
		}{
			{Recording, false, Decision{}},
			{Recording, true, Decision{Action: Stop}},
			{Idle, false, Decision{}},
			{Busy, false, Decision{}},
			{Idle, true, Decision{}},
			{Busy, true, Decision{}},
		} {
			e := proto.HotkeyEventParams{Binding: "finish", Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Front: &front}
			if got := Route(e, tc.phase, "", "", Switching{}, tc.finish); got != tc.want {
				t.Errorf("%s, %v, finish %v: %+v, want %+v", front.Name, tc.phase, tc.finish, got, tc.want)
			}
		}
	}
}

// TestRouteStrict: with Strict shortcuts, while recording only the
// bindings of the feature that started the session stop it (tap, double
// tap, the release of its long press); another feature's tap, down and up
// do nothing; Cancel routes as in the default mode, and PasteLast stops
// with Return finishing live, whatever strict says (Build's dedup counts
// its Return as the finish then).
func TestRouteStrict(t *testing.T) {
	ev := func(binding, phase string) proto.HotkeyEventParams {
		return proto.HotkeyEventParams{Binding: binding, Phase: phase}
	}
	stop := Decision{Action: Stop}
	for _, own := range Features {
		for _, start := range []struct{ name, hold string }{{"tap", ""}, {"double tap", ""}, {"long press", own + "/2"}} {
			for _, other := range Features {
				for _, tc := range []struct {
					e                 proto.HotkeyEventParams
					strict, defaultTo Decision
				}{
					{ev(other+"/0", proto.PhaseTrigger), Decision{}, stop},
					{ev(other+"/1", proto.PhaseTrigger), Decision{}, stop},
					{ev(other+"/3", proto.PhaseDown), Decision{}, stop},
					{ev(other+"/2", proto.PhaseUp), Decision{}, Decision{}},
				} {
					if other == own {
						tc.strict = tc.defaultTo
						if start.hold != "" && tc.e.Binding == start.hold {
							tc.strict, tc.defaultTo = stop, stop
						}
					} else if start.hold != "" && tc.e.Phase == proto.PhaseUp {
						tc.defaultTo = Decision{} // only the hold's own release stops
					}
					if got := Route(tc.e, Recording, start.hold, own, Switching{Current: own, Start: own}, false); got != tc.strict {
						t.Errorf("strict, %s started by %s, %+v: %+v, want %+v", own, start.name, tc.e, got, tc.strict)
					}
					if got := Route(tc.e, Recording, start.hold, "", Switching{}, false); got != tc.defaultTo {
						t.Errorf("default, %s started by %s, %+v: %+v, want %+v", own, start.name, tc.e, got, tc.defaultTo)
					}
				}
			}
		}
		for _, strict := range []string{own, ""} {
			if got := Route(ev(proto.HotkeyCancel, proto.PhaseTrigger), Recording, "", strict, Switching{Current: strict, Start: strict}, false); got != (Decision{Action: Cancel}) {
				t.Errorf("%q: cancel %+v", strict, got)
			}
			if got := Route(ev(PasteLast, proto.PhaseTrigger), Recording, "", strict, Switching{Current: strict, Start: strict}, true); got != (Decision{Action: Stop}) {
				t.Errorf("%q: paste last while recording with the finish %+v", strict, got)
			}
			if got := Route(ev(own+"/0", proto.PhaseTrigger), Idle, "", strict, Switching{Current: strict, Start: strict}, false); got != (Decision{Action: Start, Feature: own}) {
				t.Errorf("%q: idle tap %+v", strict, got)
			}
		}
	}
	if got := Route(ev("transcribe/0", proto.PhaseTrigger), Recording, "", Note, Switching{}, false); got != (Decision{}) {
		t.Errorf("strict note session, transcribe tap: %+v", got)
	}
	if got := Route(ev(Note, proto.PhaseTrigger), Recording, "", Note, Switching{}, false); got != stop {
		t.Errorf("strict note session, note tap: %+v", got)
	}
}

// TestBuildFinishDedup: a bare Return on Paste last or a feature is never
// bound (Refused), so Return finishes the recording through Finish, which
// leads.
func TestBuildFinishDedup(t *testing.T) {
	hk := func(keys string) settings.Hotkey { return settings.Hotkey{Keys: keys} }
	bound := func(p Plan, id string) bool {
		return slices.ContainsFunc(p.Bindings, func(b proto.HotkeyBinding) bool { return b.ID == id })
	}
	f := settings.Defaults().Features
	f.PasteLast = hk("Return")
	if p := Build(f, []string{"finish", PasteLast}); p.Finish == nil || bound(p, PasteLast) {
		t.Errorf("paste-last on Return: finish %+v, bound %v", p.Finish, bound(p, PasteLast))
	}
	for _, strict := range []bool{false, true} {
		f = settings.Defaults().Features
		f.StrictShortcuts = strict
		f.Translate.Hotkeys = []settings.Hotkey{hk("Return")}
		p := Build(f, []string{"finish", Translate})
		if p.Finish == nil || bound(p, ID(Translate, 0)) {
			t.Fatalf("strict %v, translate on Return: finish %+v", strict, p.Finish)
		}
		if cfg := p.Configure(true); len(cfg.Bindings) == 0 || cfg.Bindings[0].ID != "finish" {
			t.Errorf("strict %v: finish does not lead: %+v", strict, cfg.Bindings)
		}
	}
}

// A key alone is no shortcut (11-24: Delete, pressed to clear the field,
// was saved and then started a dictation in every app): Check says so and
// Build leaves it out. A modifier alone, an F-key, a mouse button and
// Cancel's Escape stay.
func TestBuildRefusesAKeyAlone(t *testing.T) {
	for keys, want := range map[string]bool{
		"Delete": true, "Space": true, "A": true, "Return": true, "ForwardDelete": true,
		"RightOption": false, "Fn": false, "F5": false, "Mouse4": false, "Option+Space": false, "Fn+Delete": false,
	} {
		c, err := Parse(keys)
		if err != nil {
			t.Fatalf("%s: %v", keys, err)
		}
		if Refused(c) != want {
			t.Errorf("Refused(%s) = %v, want %v", keys, !want, want)
		}
	}
	f := settings.Defaults().Features
	f.Transcribe.Hotkeys = []settings.Hotkey{{Keys: "Delete"}, {Keys: "RightOption"}}
	f.Cancel = settings.Hotkey{Keys: "Escape"}
	p := Build(f, []string{Transcribe})
	for _, b := range p.Bindings {
		if b.ID == ID(Transcribe, 0) {
			t.Errorf("a bare Delete is bound: %+v", b)
		}
	}
	if !slices.ContainsFunc(p.Bindings, func(b proto.HotkeyBinding) bool { return b.ID == ID(Transcribe, 1) }) || p.Cancel == nil {
		t.Errorf("Right Option or Cancel's Escape went: %+v, cancel %+v", p.Bindings, p.Cancel)
	}
	if got := ProblemsOf(Check(f), Transcribe)[0]; len(got) != 1 || got[0].Code != ProblemBareKey {
		t.Errorf("Check on a bare Delete: %+v", got)
	}
}

// TestBuildFinishBeatsCancelOnReturn: while Return finishes a recording,
// the same chord cannot also be configured as its cancelling shortcut.
func TestBuildFinishBeatsCancelOnReturn(t *testing.T) {
	f := settings.Defaults().Features
	f.Cancel = settings.Hotkey{Keys: "Return", Trigger: settings.TriggerTap}
	p := Build(f, []string{FinishID})
	if p.Finish == nil {
		t.Fatal("Return was not bound to finish the recording")
	}
	if p.Cancel != nil {
		t.Fatalf("Return was also bound to cancel: %+v", p.Cancel)
	}
}

// TestRoutePasteLastRoute: paste last pastes in Idle. While Recording it
// stops only with Return finishing live (its Return may be the finish the
// plan dropped for it); with the setting off, or in a session the plan
// never binds Finish for (Translate, Rewrite, a note), it waits, as in
// Busy.
func TestRoutePasteLastRoute(t *testing.T) {
	e := proto.HotkeyEventParams{Binding: PasteLast, Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap}
	if got := Route(e, Recording, "", "", Switching{}, true); got != (Decision{Action: Stop}) {
		t.Errorf("recording with the finish: %+v", got)
	}
	if got := Route(e, Recording, "", "", Switching{}, false); got != (Decision{}) {
		t.Errorf("recording without the finish: %+v", got)
	}
	if got := Route(e, Idle, "", "", Switching{}, false); got != (Decision{Action: Paste}) {
		t.Errorf("idle: %+v", got)
	}
	if got := Route(e, Busy, "", "", Switching{}, false); got != (Decision{}) {
		t.Errorf("busy: %+v", got)
	}
}

// TestCheckSGLive: SGLive's shortcut clashes with the others like any tap,
// and only while SGLive is on.
func TestCheckSGLive(t *testing.T) {
	f := settings.Features{Task: settings.Hotkey{Keys: "Option+J"}, TasksOn: true}
	f.SGLive = settings.SGLive{On: true, Shortcut: settings.Hotkey{Keys: "Option+J"}}
	if p := Check(f); len(p) != 1 || p[0].Feature != SGLive || p[0].Code != ProblemConflict || p[0].Other != Task {
		t.Fatalf("%+v", p)
	}
	f.Task.Keys, f.SessionsOn, f.Sessions[0] = "", true, f.SGLive.Shortcut
	if p := Check(f); len(p) != 1 || p[0].Feature != SGLive || p[0].Other != Session1 {
		t.Fatalf("a session's keys: %+v", p)
	}
	f.SGLive.On = false
	if p := Check(f); len(p) != 0 {
		t.Fatalf("SGLive is off: %+v", p)
	}
}

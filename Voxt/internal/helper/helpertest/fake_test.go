package helpertest

import (
	"bufio"
	"bytes"
	"io"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// TestHotkeyConfigureKeepsTheNewest: hotkey.configure requests can
// complete out of order; an older one landing last changes nothing, so
// the helper's final bindings are the newest configuration's.
func TestHotkeyConfigureKeepsTheNewest(t *testing.T) {
	f := &fake{opts: map[string]string{}, out: bufio.NewWriter(io.Discard), trusted: true}
	bind := func(id string) proto.HotkeyBinding {
		return proto.HotkeyBinding{ID: id, Modifiers: map[string]string{proto.ModFn: proto.SideAny}, Behavior: proto.BehaviorTap}
	}
	configure := func(p proto.HotkeyConfigureParams) {
		m, err := proto.NewRequest("1", proto.MethodHotkeyConfigure, p)
		if err != nil {
			t.Fatal(err)
		}
		f.hotkeys(m)
	}
	recording := proto.HotkeyConfigureParams{Bindings: []proto.HotkeyBinding{bind("transcribe/0"), bind("finish")}, Generation: 1}
	stopped := proto.HotkeyConfigureParams{Bindings: []proto.HotkeyBinding{bind("transcribe/0")}, Generation: 2}
	configure(stopped)
	configure(recording) // decided first, lands last
	if f.hkGen != 2 || len(f.hkBindings) != 1 || f.hkBindings[0].ID != "transcribe/0" || f.bindings != 1 {
		t.Errorf("an older configuration landed last and won: gen %d, bindings %+v", f.hkGen, f.hkBindings)
	}
	// In order, each applies.
	configure(recording)
	configure(stopped)
	if f.hkGen != 2 || len(f.hkBindings) != 1 {
		t.Errorf("in-order configures: gen %d, bindings %+v", f.hkGen, f.hkBindings)
	}
	// Generation-less configurations (an old app) apply over one another.
	old := &fake{opts: map[string]string{}, out: bufio.NewWriter(io.Discard), trusted: true}
	m, err := proto.NewRequest("1", proto.MethodHotkeyConfigure, proto.HotkeyConfigureParams{Bindings: []proto.HotkeyBinding{bind("finish")}})
	if err != nil {
		t.Fatal(err)
	}
	old.hotkeys(m)
	m, err = proto.NewRequest("2", proto.MethodHotkeyConfigure, proto.HotkeyConfigureParams{})
	if err != nil {
		t.Fatal(err)
	}
	old.hotkeys(m)
	if len(old.hkBindings) != 0 {
		t.Errorf("generation-less configure: bindings %+v", old.hkBindings)
	}
}

// TestScreenLook: a look lists controls of the app in front, each look has
// its own view id, and a missing permission is named.
func TestScreenLook(t *testing.T) {
	look := func(f *fake) (r proto.ScreenLookResult, m proto.Message) {
		t.Helper()
		var line bytes.Buffer
		f.out = bufio.NewWriter(&line)
		req, err := proto.NewRequest("1", proto.MethodScreenLook, proto.ScreenLookParams{Hide: 1})
		if err != nil {
			t.Fatal(err)
		}
		f.serve(req)
		if m, err = proto.Decode(line.Bytes()); err != nil {
			t.Fatal(err)
		}
		if m.Error == nil {
			if err := m.DecodeResult(&r); err != nil {
				t.Fatal(err)
			}
		}
		return r, m
	}
	f := &fake{opts: map[string]string{}, hello: true, trusted: true, screen: true}
	first, _ := look(f)
	second, _ := look(f)
	if first.App != "Slack" || len(first.Controls) != 3 || len(first.JPEG) == 0 || first.View == second.View || first.Window != second.Window {
		t.Errorf("two looks: %+v, %+v", first, second)
	}
	for want, f := range map[string]*fake{
		proto.PermissionAccessibility:   {opts: map[string]string{}, hello: true, screen: true},
		proto.PermissionScreenRecording: {opts: map[string]string{}, hello: true, trusted: true},
	} {
		if _, m := look(f); m.Error == nil || m.Error.Code != proto.CodePermissionDenied || !strings.Contains(string(m.Error.Data), want) {
			t.Errorf("without %s: %+v", want, m.Error)
		}
	}
}

// TestScreenPress: the fake keeps the helper's rules: a watch first, the
// newest look only, each target once, and nothing after the user's input or
// a cancel.
func TestScreenPress(t *testing.T) {
	start := func(opts map[string]string) func(id, method string, params any) []proto.Message {
		f := &fake{opts: opts, hello: true, trusted: true, screen: true}
		return func(id, method string, params any) (got []proto.Message) {
			t.Helper()
			var out bytes.Buffer
			f.out = bufio.NewWriter(&out)
			req, err := proto.NewRequest(id, method, params)
			if err != nil {
				t.Fatal(err)
			}
			f.serve(req)
			for line := range bytes.Lines(out.Bytes()) {
				m, err := proto.Decode(line)
				if err != nil {
					t.Fatal(err)
				}
				got = append(got, m)
			}
			return got
		}
	}
	aim := func(call func(string, string, any) []proto.Message, view string) (r proto.ScreenTargetResult) {
		t.Helper()
		if err := call("t", proto.MethodScreenTarget, proto.ScreenTargetParams{View: view, Action: proto.ScreenClick, Control: 3})[0].DecodeResult(&r); err != nil {
			t.Fatal(err)
		}
		return r
	}
	outcome := func(m proto.Message) (r proto.ScreenActResult) {
		t.Helper()
		if err := m.DecodeResult(&r); err != nil {
			t.Fatal(err)
		}
		return r
	}

	call := start(map[string]string{})
	call("1", proto.MethodScreenLook, proto.ScreenLookParams{})
	found := aim(call, "view-1")
	if found.Target == "" || !slices.Equal(found.Labels, []string{"Send"}) {
		t.Errorf("target: %+v", found)
	}
	act := func(target string) proto.Message {
		return call("a", proto.MethodScreenAct, proto.ScreenActParams{Target: target})[0]
	}
	if m := act(found.Target); m.Error == nil || m.Error.Code != proto.CodeBadRequest {
		t.Errorf("without a watch: %+v", m)
	}
	call("w", proto.MethodScreenWatch, proto.ScreenWatchParams{On: true})
	if r := outcome(act(found.Target)); r.Result != proto.ScreenDone {
		t.Errorf("act: %+v", r)
	}
	if r := outcome(act(found.Target)); r.Result != proto.ScreenViewChanged {
		t.Errorf("the same target again: %+v", r)
	}
	found = aim(call, "view-1")
	call("2", proto.MethodScreenLook, proto.ScreenLookParams{})
	if r := outcome(act(found.Target)); r.Result != proto.ScreenViewChanged {
		t.Errorf("a target of the look before: %+v", r)
	}
	if r := aim(call, "view-1"); r.Result != proto.ScreenViewChanged || r.Target != "" {
		t.Errorf("the look before: %+v", r)
	}

	for _, tc := range []struct {
		params proto.ScreenTargetParams
		found  proto.ScreenTargetResult // but for its target
		act    proto.ScreenActResult
	}{
		{proto.ScreenTargetParams{View: "view-2", Action: proto.ScreenType, Text: "hi"}, proto.ScreenTargetResult{},
			proto.ScreenActResult{Result: proto.ScreenDone, Via: "key", Change: "seen", Checked: "value"}},
		{proto.ScreenTargetParams{View: "view-2", Action: proto.ScreenKey, Key: "Enter"},
			proto.ScreenTargetResult{Labels: []string{"Note", "Send"}, Editable: true}, proto.ScreenActResult{Result: proto.ScreenDone, Via: "key"}},
		{proto.ScreenTargetParams{Action: proto.ScreenKey, Key: "Command+a", Front: 812},
			proto.ScreenTargetResult{Editable: true}, proto.ScreenActResult{Result: proto.ScreenDone, Via: "key"}},
		{proto.ScreenTargetParams{Action: proto.ScreenOpenApp, Name: "TextEdit"}, proto.ScreenTargetResult{},
			proto.ScreenActResult{Result: proto.ScreenDone, Via: "app"}},
		{proto.ScreenTargetParams{Action: proto.ScreenKey, Key: "Command+a", Front: 1},
			proto.ScreenTargetResult{Result: proto.ScreenViewChanged, Reason: proto.ScreenAnotherApp}, proto.ScreenActResult{Result: proto.ScreenViewChanged}},
		{proto.ScreenTargetParams{Action: proto.ScreenOpenApp, Name: "Nothing"},
			proto.ScreenTargetResult{Result: proto.ScreenFailed}, proto.ScreenActResult{Result: proto.ScreenViewChanged}},
	} {
		var found proto.ScreenTargetResult
		if err := call("t", proto.MethodScreenTarget, tc.params)[0].DecodeResult(&found); err != nil {
			t.Fatal(err)
		}
		r := outcome(act(found.Target))
		if (found.Target == "") != (tc.found.Result != "") {
			t.Errorf("%+v: target %q", tc.params, found.Target)
		}
		if found.Target, found.Message, r.Message = "", "", ""; !reflect.DeepEqual(found, tc.found) || r != tc.act {
			t.Errorf("%+v: %+v, then %+v", tc.params, found, r)
		}
	}

	// What the helper refuses, the fake does not let through, or a test would hide it.
	if m := call("t", proto.MethodScreenTarget, proto.ScreenTargetParams{Action: proto.ScreenKey, Key: "Command+a"})[0]; m.Error == nil || m.Error.Code != proto.CodeBadRequest {
		t.Errorf("a key without a look or an app: %+v", m)
	}

	call = start(map[string]string{"screen-act": proto.ScreenUserInput})
	call("1", proto.MethodScreenLook, proto.ScreenLookParams{})
	call("w", proto.MethodScreenWatch, proto.ScreenWatchParams{On: true})
	got := call("a", proto.MethodScreenAct, proto.ScreenActParams{Target: aim(call, "view-1").Target})
	if len(got) != 2 || got[0].Method != proto.MethodScreenUserInput || outcome(got[1]).Reason != proto.ScreenUserInput {
		t.Errorf("the user's input: %+v", got)
	}

	for _, change := range []string{proto.ScreenSeen, proto.ScreenNone} {
		call = start(map[string]string{"screen-act": change})
		call("1", proto.MethodScreenLook, proto.ScreenLookParams{})
		call("w", proto.MethodScreenWatch, proto.ScreenWatchParams{On: true})
		r := outcome(call("a", proto.MethodScreenAct, proto.ScreenActParams{Target: aim(call, "view-1").Target})[0])
		if r.Result != proto.ScreenDone || r.Change != change || (r.Checked != "") != (change == proto.ScreenSeen) {
			t.Errorf("the change %s: %+v", change, r)
		}
	}

	call = start(map[string]string{"screen-act": "hang"})
	call("1", proto.MethodScreenLook, proto.ScreenLookParams{})
	call("w", proto.MethodScreenWatch, proto.ScreenWatchParams{On: true})
	if got := call("a", proto.MethodScreenAct, proto.ScreenActParams{Target: aim(call, "view-1").Target}); len(got) != 0 {
		t.Errorf("an act that hangs answered: %+v", got)
	}
	got = call("c", proto.MethodJobCancel, proto.CancelParams{Job: "a"})
	if len(got) != 2 || got[0].ID != "a" || outcome(got[0]).Reason != proto.ScreenCancelled {
		t.Errorf("cancel: %+v", got)
	}
}

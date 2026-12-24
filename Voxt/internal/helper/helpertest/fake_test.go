package helpertest

import (
	"bufio"
	"bytes"
	"io"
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

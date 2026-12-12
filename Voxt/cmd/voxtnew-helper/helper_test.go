//go:build linux

package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

func TestHelperHelloAndPermissions(t *testing.T) {
	var out bytes.Buffer
	srv := newServer(&out)
	defer srv.cleanup()

	helloReq, err := proto.NewRequest("c1", proto.MethodHello, proto.HelloParams{Protocol: proto.Version, App: "2.2.0"})
	if err != nil {
		t.Fatal(err)
	}
	if quit := srv.handle(helloReq); quit {
		t.Fatal("hello requested quit")
	}
	line := strings.TrimSpace(out.String())
	resp, err := proto.Decode([]byte(line))
	if err != nil {
		t.Fatalf("decode hello response: %v (%q)", err, line)
	}
	if resp.Error != nil {
		t.Fatalf("hello error: %v", resp.Error)
	}
	var hr proto.HelloResult
	if err := resp.DecodeResult(&hr); err != nil {
		t.Fatal(err)
	}
	if hr.Protocol != proto.Version || hr.PID <= 0 || len(hr.Methods) < 20 {
		t.Fatalf("unexpected hello result: %+v", hr)
	}

	out.Reset()
	permReq, _ := proto.NewRequest("c2", proto.MethodPermissionsStatus, proto.Empty{})
	srv.dispatch(permReq)
	resp, err = proto.Decode([]byte(strings.TrimSpace(out.String())))
	if err != nil {
		t.Fatal(err)
	}
	var pr proto.PermissionsResult
	if err := resp.DecodeResult(&pr); err != nil {
		t.Fatal(err)
	}
	if pr.Microphone != proto.PermGranted {
		t.Errorf("expected microphone granted on Fedora with pw-record/arecord, got %q", pr.Microphone)
	}
}

func TestHotkeyChordMatching(t *testing.T) {
	var out bytes.Buffer
	srv := newServer(&out)
	defer srv.cleanup()

	st := srv.hotkeys.configure(proto.HotkeyConfigureParams{
		Generation: 1,
		Bindings: []proto.HotkeyBinding{
			{
				ID:        "transcribe/0",
				Modifiers: map[string]string{proto.ModOption: proto.SideRight},
				Behavior:  proto.BehaviorTap,
			},
		},
	})
	if st.Bindings != 1 {
		t.Fatalf("bindings = %d, want 1", st.Bindings)
	}

	// Simulate pressing and releasing Right Alt (Option).
	srv.hotkeys.onKey(keyRightAlt, true)
	srv.hotkeys.onKey(keyRightAlt, false)

	line := strings.TrimSpace(out.String())
	if line == "" {
		t.Fatal("expected hotkey.event notification for Right Option tap")
	}
	msg, err := proto.Decode([]byte(line))
	if err != nil {
		t.Fatal(err)
	}
	if msg.Method != proto.MethodHotkeyEvent {
		t.Fatalf("method = %q, want hotkey.event", msg.Method)
	}
	var ev proto.HotkeyEventParams
	if err := msg.DecodeParams(&ev); err != nil {
		t.Fatal(err)
	}
	if ev.Binding != "transcribe/0" || ev.Phase != proto.PhaseTrigger || ev.Behavior != proto.BehaviorTap {
		t.Fatalf("unexpected hotkey event: %+v", ev)
	}
}

func TestSelectionWithoutCopyIgnoresPrimary(t *testing.T) {
	fakeCommands := t.TempDir()
	if err := os.WriteFile(filepath.Join(fakeCommands, "wl-paste"), []byte("#!/bin/sh\necho stale-primary\n"), 0700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", fakeCommands)
	var out bytes.Buffer
	srv := newServer(&out)
	defer srv.cleanup()
	req, err := proto.NewRequest("selection", proto.MethodTextSelection, proto.SelectionParams{})
	if err != nil {
		t.Fatal(err)
	}
	srv.handleTextSelection(req)
	response, err := proto.Decode(bytes.TrimSpace(out.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	var result proto.SelectionResult
	if err := response.DecodeResult(&result); err != nil {
		t.Fatal(err)
	}
	if result.Text != "" || result.Via != proto.ViaNone {
		t.Fatalf("selection = %+v, want no current selection", result)
	}
}

func TestPasteRejectsChangedTarget(t *testing.T) {
	// No GNOME connection or clipboard commands. A rejected target needs neither.
	t.Setenv("PATH", t.TempDir())
	var out bytes.Buffer
	srv := newServer(&out)
	defer srv.cleanup()
	req, err := proto.NewRequest("paste", proto.MethodTextPaste, proto.PasteParams{Text: "dictation", TargetPID: 42})
	if err != nil {
		t.Fatal(err)
	}
	srv.handleTextPaste(req)
	response, err := proto.Decode(bytes.TrimSpace(out.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	var result proto.PasteResult
	if err := response.DecodeResult(&result); err != nil {
		t.Fatal(err)
	}
	if result.Posted || result.Front == nil || result.Front.PID == 42 {
		t.Fatalf("paste = %+v, want current app and no keystroke", result)
	}
}

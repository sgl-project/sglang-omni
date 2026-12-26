//go:build windows

package main

import (
	"runtime"
	"testing"
	"unsafe"

	"golang.org/x/sys/windows"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

func TestSelectionDecision(t *testing.T) {
	tests := []struct {
		name      string
		probe     selectionProbe
		allowCopy bool
		want      selectionDecision
	}{
		{
			name:  "UIA range wins over copy",
			probe: selectionProbe{available: true, hasSelection: true, text: "selected"},
			want:  selectionDecision{text: "selected", via: proto.ViaAXRange},
		},
		{
			name:      "caret never copies",
			probe:     selectionProbe{available: true},
			allowCopy: true,
			want:      selectionDecision{via: proto.ViaNone},
		},
		{
			name:      "unknown selection never copies",
			allowCopy: true,
			want:      selectionDecision{via: proto.ViaNone},
		},
		{
			name:      "unreadable nonempty selection can copy",
			probe:     selectionProbe{available: true, hasSelection: true},
			allowCopy: true,
			want:      selectionDecision{via: proto.ViaNone, copyNext: true},
		},
		{
			name:  "copy policy belongs to caller",
			probe: selectionProbe{available: true, hasSelection: true},
			want:  selectionDecision{via: proto.ViaNone},
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if got := decideSelection(test.probe, test.allowCopy); got != test.want {
				t.Fatalf("decideSelection() = %+v, want %+v", got, test.want)
			}
		})
	}
}

func TestEditProbe(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	const emSetSel = 0x00B1
	create := func(class string) uintptr {
		name, _ := windows.UTF16PtrFromString(class)
		text, _ := windows.UTF16PtrFromString("hello world")
		window, _, err := user32.NewProc("CreateWindowExW").Call(0, uintptr(unsafe.Pointer(name)), uintptr(unsafe.Pointer(text)),
			0, 0, 0, 100, 20, 0, 0, 0, 0)
		if window == 0 {
			t.Fatalf("create %s: %v", class, err)
		}
		t.Cleanup(func() { user32.NewProc("DestroyWindow").Call(window) })
		return window
	}
	edit := create("Edit")
	if got, want := editProbe(edit), (selectionProbe{available: true}); got != want {
		t.Errorf("caret only: %+v, want %+v", got, want)
	}
	user32.NewProc("SendMessageW").Call(edit, emSetSel, 0, 5)
	if got, want := editProbe(edit), (selectionProbe{available: true, hasSelection: true}); got != want {
		t.Errorf("selected: %+v, want %+v", got, want)
	}
	if got := editProbe(create("Static")); got != (selectionProbe{}) {
		t.Errorf("another control: %+v, want nothing known", got)
	}
}

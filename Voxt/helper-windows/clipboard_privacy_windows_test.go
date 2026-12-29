//go:build windows

package main

import (
	"context"
	"encoding/binary"
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"testing"
	"time"
	"unsafe"

	"golang.org/x/sys/windows"
)

func TestTemporaryPastePrivacy(t *testing.T) {
	// A window station owns its clipboard. Switch stations only in a process
	// dedicated to this test, before opening the clipboard or initializing OLE.
	const child = "VOXT_TEST_PRIVATE_CLIPBOARD"
	if os.Getenv(child) == "" {
		ctx, cancel := context.WithTimeout(t.Context(), 15*time.Second)
		defer cancel()
		cmd := exec.CommandContext(ctx, os.Args[0], "-test.run=^TestTemporaryPastePrivacy$")
		cmd.Env = append(os.Environ(), child+"=1")
		if output, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("%v\n%s", err, output)
		}
		return
	}
	runtime.LockOSThread()
	name := windows.StringToUTF16Ptr(fmt.Sprintf("VoxtClipboardTest-%d", os.Getpid()))
	station, _, err := user32.NewProc("CreateWindowStationW").Call(0, 0, 0x000f037f, 0)
	if station == 0 {
		t.Fatalf("CreateWindowStation: %v", err)
	}
	var stationName [256]uint16
	var size uint32
	const nameIndex = 2
	if ok, _, err := user32.NewProc("GetUserObjectInformationW").Call(station, nameIndex,
		uintptr(unsafe.Pointer(&stationName[0])), unsafe.Sizeof(stationName), uintptr(unsafe.Pointer(&size))); ok == 0 {
		t.Fatalf("GetUserObjectInformation: %v", err)
	}
	if got := windows.UTF16ToString(stationName[:]); got == "" || got == "WinSta0" {
		t.Fatalf("not a private window station: %q", got)
	}
	if ok, _, err := user32.NewProc("SetProcessWindowStation").Call(station); ok == 0 {
		t.Fatalf("SetProcessWindowStation: %v", err)
	}
	desktop, _, err := user32.NewProc("CreateDesktopW").Call(uintptr(unsafe.Pointer(name)), 0, 0, 0, 0x01ff, 0)
	if desktop == 0 {
		t.Fatalf("CreateDesktop: %v", err)
	}
	if ok, _, err := user32.NewProc("SetThreadDesktop").Call(desktop); ok == 0 {
		t.Fatalf("SetThreadDesktop: %v", err)
	}
	if result, _, _ := ole32.NewProc("OleInitialize").Call(0); int32(result) < 0 {
		t.Fatal(hresultError("OleInitialize", result))
	}
	defer ole32.NewProc("OleUninitialize").Call()

	if _, err := snapshotAndSetClipboard("explicit copy", false); err != nil {
		t.Fatal(err)
	}
	checkPasteClipboard(t, "explicit copy", false)
	const dictation = "temporary dictation 🎙"
	snapshot, err := snapshotAndSetClipboard(dictation, true)
	if err != nil {
		t.Fatal(err)
	}
	checkPasteClipboard(t, dictation, true)
	if restored, taken, err := snapshot.restore(); err != nil || !restored || taken {
		t.Fatalf("restore: restored=%t taken=%t err=%v", restored, taken, err)
	}
	checkPasteClipboard(t, "explicit copy", false)
}

func checkPasteClipboard(t *testing.T, want string, private bool) {
	t.Helper()
	if text, err := clipboardText(); err != nil || text != want {
		t.Fatalf("clipboard text = %q, %v, want %q", text, err, want)
	}
	if err := openClipboard(); err != nil {
		t.Fatal(err)
	}
	defer procCloseClipboard.Call()
	for _, name := range []string{"ExcludeClipboardContentFromMonitorProcessing", "CanIncludeInClipboardHistory", "CanUploadToCloudClipboard"} {
		format, _, err := procRegisterClipboardFormat.Call(uintptr(unsafe.Pointer(windows.StringToUTF16Ptr(name))))
		if format == 0 {
			t.Fatal(err)
		}
		present, _, _ := procIsClipboardFormatAvailable.Call(format)
		if (present != 0) != private {
			t.Errorf("%s present = %t, want %t", name, present != 0, private)
		} else if private {
			data, err := clipboardBytes(format)
			if err != nil || len(data) < 4 || binary.LittleEndian.Uint32(data) != 0 {
				t.Errorf("%s = %x, %v, want DWORD zero", name, data, err)
			}
		}
	}
}

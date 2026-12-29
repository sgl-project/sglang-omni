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
			if cmd.ProcessState != nil && cmd.ProcessState.ExitCode() == 77 {
				t.Skipf("private station unavailable: %s", output)
			}
			t.Fatalf("%v\n%s", err, output)
		}
		return
	}
	runtime.LockOSThread()
	desktopID := fmt.Sprintf("VoxtClipboardTest-%d-%d", os.Getpid(), time.Now().UnixNano())
	name := windows.StringToUTF16Ptr(desktopID)
	// CWF_CREATE_ONLY forbids reusing any existing station. Use a unique name.
	station, _, err := user32.NewProc("CreateWindowStationW").Call(uintptr(unsafe.Pointer(name)), 1, 0x000f, 0)
	if station == 0 {
		if err == windows.ERROR_ACCESS_DENIED {
			fmt.Fprint(os.Stderr, err)
			os.Exit(77)
		}
		t.Fatalf("CreateWindowStation: %v", err)
	}
	var stationName [256]uint16
	var size uint32
	const nameIndex = 2
	if ok, _, err := user32.NewProc("GetUserObjectInformationW").Call(station, nameIndex,
		uintptr(unsafe.Pointer(&stationName[0])), unsafe.Sizeof(stationName), uintptr(unsafe.Pointer(&size))); ok == 0 {
		t.Fatalf("GetUserObjectInformation: %v", err)
	}
	stationID := windows.UTF16ToString(stationName[:])
	if got := stationID; got != desktopID {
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
	if userObjectName(station) != stationID {
		t.Fatal("lost isolated window station")
	}
	active, _, _ := procGetWindowStation.Call()
	if userObjectName(active) != stationID {
		t.Fatal("wrong clipboard station")
	}
	if result, _, _ := ole32.NewProc("OleInitialize").Call(0); int32(result) < 0 {
		t.Fatal(hresultError("OleInitialize", result))
	}
	defer ole32.NewProc("OleUninitialize").Call()

	release, err := openClipboard()
	if err != nil {
		t.Fatal(err)
	}
	owner, _, _ := user32.NewProc("GetOpenClipboardWindow").Call()
	thread, _, _ := user32.NewProc("GetWindowThreadProcessId").Call(owner, 0)
	visible, _, _ := user32.NewProc("IsWindowVisible").Call(owner)
	empty, _, _ := procEmptyClipboard.Call()
	assigned, _, _ := user32.NewProc("GetClipboardOwner").Call()
	release()
	stillAlive, _, _ := user32.NewProc("IsWindow").Call(owner)
	if owner == 0 || thread != uintptr(windows.GetCurrentThreadId()) || visible != 0 || empty == 0 || assigned != owner || stillAlive != 0 {
		t.Fatal("clipboard must use a temporary invisible owner on this thread")
	}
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
	stale, err := snapshotAndSetClipboard("second temporary paste", true)
	if err != nil {
		t.Fatal(err)
	}
	if err = setClipboardText("new copy"); err != nil {
		t.Fatal(err)
	}
	if restored, taken, err := stale.restore(); err != nil || restored || !taken {
		t.Fatalf("stale restore: %v %v %v", restored, taken, err)
	}
	checkPasteClipboard(t, "new copy", false)
}

func checkPasteClipboard(t *testing.T, want string, private bool) {
	t.Helper()
	if text, err := clipboardText(); err != nil || text != want {
		t.Fatalf("clipboard text = %q, %v, want %q", text, err, want)
	}
	release, err := openClipboard()
	if err != nil {
		t.Fatal(err)
	}
	defer release()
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

func TestFocusedIDMustSurvivePaste(t *testing.T) {
	lost := fmt.Errorf("synthetic missing id")
	if matchesFocusedID(0, 8, nil) || !matchesFocusedID(0, 0, lost) {
		t.Fatal("a control gaining an ID must be reselected before paste")
	}
	if matchesFocusedID(7, 0, lost) || matchesFocusedID(7, 0, nil) || matchesFocusedID(7, 8, nil) || matchesFocusedID(7, 7, lost) || !matchesFocusedID(7, 7, nil) {
		t.Fatal("focus verification must reject a missing, unreadable or replaced id")
	}
}

// Exercise the real window lifecycle without opening a clipboard.
func TestClipboardOwnerWindow(t *testing.T) {
	var window uintptr
	closed := false
	alive := func() bool {
		if window == 0 {
			return false
		}
		thread, _, _ := user32.NewProc("GetWindowThreadProcessId").Call(window, 0)
		visible, _, _ := user32.NewProc("IsWindowVisible").Call(window)
		return thread == uintptr(windows.GetCurrentThreadId()) && visible == 0
	}
	release, err := withClipboardOwner(func(hwnd uintptr) bool {
		window = hwnd
		return alive()
	}, func() { closed = alive() })
	if err != nil {
		t.Fatal(err)
	}
	release()
	valid, _, _ := user32.NewProc("IsWindow").Call(window)
	if !closed || valid != 0 {
		t.Fatal("owner did not span exactly one clipboard transaction")
	}
}

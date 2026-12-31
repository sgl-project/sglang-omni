//go:build windows

package main

import (
	"bytes"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"
	"unsafe"

	"golang.org/x/sys/windows"
)

const (
	clipboardRoleEnv = "VOXT_CLIPBOARD_TEST"
	copiedText       = "copied by the user"
)

var (
	procCreateWindow        = user32.NewProc("CreateWindowExW")
	procCreateDesktop       = user32.NewProc("CreateDesktopW")
	procCreateWindowStation = user32.NewProc("CreateWindowStationW")
	procGetWindowStation    = user32.NewProc("GetProcessWindowStation")
	procGetUserObjectInfo   = user32.NewProc("GetUserObjectInformationW")
	procOleGetClipboard     = ole32.NewProc("OleGetClipboard")
	procReleaseStgMedium    = ole32.NewProc("ReleaseStgMedium")
	procSetWindowStation    = user32.NewProc("SetProcessWindowStation")
)

// TestRestoredClipboardAnswersOtherPrograms: after a paste put the user's clipboard back, a program
// that asks OLE for it, as Firefox does, gets it, although the helper's thread waits for its next job, and the
// HTML and the picture beside the text are still there.
func TestRestoredClipboardAnswersOtherPrograms(t *testing.T) {
	switch os.Getenv(clipboardRoleEnv) {
	case "helper":
		restoreAndRead(t)
	case "copier":
		ownDesktop(t)
		copyAsUser(t)
	case "reader":
		readClipboard(t)
	default:
		runOnOwnClipboard(t)
	}
}

// runOnOwnClipboard starts this test again in a window station of its own, which has its own clipboard.
func runOnOwnClipboard(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	const allAccess = 0x000f037f
	original, _, _ := procGetWindowStation.Call()
	station, _, err := procCreateWindowStation.Call(0, 0, allAccess, 0)
	if station == 0 {
		t.Skipf("no window station: %v", err)
	}
	name := userObjectName(station)
	if name == "" || name == "WinSta0" {
		t.Fatalf("window station %q is the user's", name)
	}
	if ok, _, err := procSetWindowStation.Call(station); ok == 0 {
		t.Skipf("SetProcessWindowStation: %v", err)
	}
	desktop, _, err := procCreateDesktop.Call(uintptr(unsafe.Pointer(windows.StringToUTF16Ptr("voxt-test"))), 0, 0, 0, 0x01ff, 0)
	procSetWindowStation.Call(original)
	if desktop == 0 {
		t.Skipf("CreateDesktop: %v", err)
	}
	runClipboardRole(t, "helper", name+`\voxt-test`, 30*time.Second)
}

func userObjectName(object uintptr) string {
	const nameIndex = 2
	var name [256]uint16
	var length uint32
	procGetUserObjectInfo.Call(object, nameIndex, uintptr(unsafe.Pointer(&name[0])), unsafe.Sizeof(name), uintptr(unsafe.Pointer(&length)))
	return windows.UTF16ToString(name[:])
}

// runClipboardRole runs this test in a new process on a desktop and fails if it does not end in time.
func runClipboardRole(t *testing.T, role, desktop string, limit time.Duration) {
	t.Helper()
	output, err := os.Create(filepath.Join(t.TempDir(), role+".txt"))
	if err != nil {
		t.Fatal(err)
	}
	defer output.Close()
	handle := windows.Handle(output.Fd())
	if err := windows.SetHandleInformation(handle, windows.HANDLE_FLAG_INHERIT, windows.HANDLE_FLAG_INHERIT); err != nil {
		t.Fatal(err)
	}
	t.Setenv(clipboardRoleEnv, role)
	command := windows.StringToUTF16Ptr(windows.ComposeCommandLine([]string{os.Args[0], "-test.run=^TestRestoredClipboardAnswersOtherPrograms$", "-test.v"}))
	startup := windows.StartupInfo{Flags: windows.STARTF_USESTDHANDLES, StdOutput: handle, StdErr: handle, Desktop: windows.StringToUTF16Ptr(desktop)}
	startup.Cb = uint32(unsafe.Sizeof(startup))
	var process windows.ProcessInformation
	if err := windows.CreateProcess(nil, command, nil, nil, true, windows.CREATE_NO_WINDOW, nil, nil, &startup, &process); err != nil {
		t.Fatal(err)
	}
	defer windows.CloseHandle(process.Process)
	defer windows.CloseHandle(process.Thread)
	event, _ := windows.WaitForSingleObject(process.Process, uint32(limit.Milliseconds()))
	if event != windows.WAIT_OBJECT_0 {
		windows.TerminateProcess(process.Process, 1)
		windows.WaitForSingleObject(process.Process, windows.INFINITE)
	}
	var code uint32
	windows.GetExitCodeProcess(process.Process, &code)
	text, _ := os.ReadFile(output.Name())
	t.Logf("%s:\n%s", role, text)
	if event != windows.WAIT_OBJECT_0 {
		t.Fatalf("%s still waits after %s", role, limit)
	} else if code != 0 {
		t.Fatalf("%s failed", role)
	}
}

// ownDesktop is this process's desktop, after a check that it has not the user's clipboard.
func ownDesktop(t *testing.T) string {
	station, _, _ := procGetWindowStation.Call()
	name := userObjectName(station)
	if name == "" || name == "WinSta0" {
		t.Fatalf("window station %q is the user's", name)
	}
	return name + `\voxt-test`
}

// copied is what a user copied from a page: text, its HTML and a picture of one pixel.
func copied() map[uintptr][]byte {
	html, _, _ := procRegisterClipboardFormat.Call(uintptr(unsafe.Pointer(windows.StringToUTF16Ptr("HTML Format"))))
	picture := make([]byte, 44)
	picture[0], picture[4], picture[8], picture[12], picture[14], picture[40] = 40, 1, 1, 1, 24, 0xff
	return map[uintptr][]byte{html: []byte("<b>copied</b>\x00"), clipboardDIB: picture}
}

func copyAsUser(t *testing.T) {
	if err := setClipboardText(copiedText); err != nil {
		t.Fatal(err)
	}
	release, err := openClipboard()
	if err != nil {
		t.Fatal(err)
	}
	defer release()
	for number, data := range copied() {
		if err := addToClipboard(clipboardFormat{number, data}); err != nil {
			t.Fatal(err)
		}
	}
}

func restoreAndRead(t *testing.T) {
	desktop := ownDesktop(t)
	runClipboardRole(t, "copier", desktop, 5*time.Second)
	// The copy is text with a picture of itself: no picture for Rewrite.
	if jpeg, err := clipboardImage(0); err != nil || jpeg != nil {
		t.Fatalf("clipboard.image beside text: %d bytes, %v", len(jpeg), err)
	}
	thread, err := startAutomationThread()
	if err != nil {
		t.Fatal(err)
	}
	defer thread.close()
	restored := false
	thread.call(func(*comObject) {
		var snapshot *clipboardSnapshot
		if snapshot, err = snapshotAndSetClipboard("dictated", true); err == nil {
			restored, _, err = snapshot.restore()
		}
	})
	if err != nil || !restored {
		t.Fatalf("restored %v: %v", restored, err)
	}
	runClipboardRole(t, "reader", desktop, 5*time.Second)
	thread.call(func(*comObject) {
		keepsNewCopy(t)
		keepsTextOverUnreadable(t)
	})
}

// keepsNewCopy copies while the restore waits for a clipboard that another program holds.
func keepsNewCopy(t *testing.T) {
	snapshot, err := snapshotAndSetClipboard("dictated", true)
	if err != nil {
		t.Fatal(err)
	}
	held, blocked, copied := make(chan struct{}), make(chan struct{}), make(chan error, 1)
	go func() {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		// Only an owner window keeps others out: two opens without one can both succeed.
		class := unsafe.Pointer(windows.StringToUTF16Ptr("STATIC"))
		window, _, _ := procCreateWindow.Call(0, uintptr(class), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
		defer user32.NewProc("DestroyWindow").Call(window)
		opened, _, err := procOpenClipboard.Call(window)
		close(held)
		if opened == 0 {
			copied <- err
			return
		}
		<-blocked
		data := []byte("n\x00e\x00w\x00\x00\x00")
		err = replaceClipboard([]clipboardFormat{{clipboardUnicodeText, data}})
		procCloseClipboard.Call()
		copied <- err
	}()
	<-held
	// Prove the competing owner holds the clipboard before letting it
	// write. The restore must check the sequence after acquiring it.
	opened, _, _ := procOpenClipboard.Call(0)
	if opened != 0 {
		procCloseClipboard.Call()
		t.Error("unexpectedly opened the clipboard while held by a different window")
	}
	close(blocked)
	restored, taken, err := snapshot.restore()
	if copyErr := <-copied; copyErr != nil {
		t.Fatal(copyErr)
	}
	if text, _ := clipboardText(); restored || !taken || err != nil || text != "new" {
		t.Errorf("restored %v, taken %v, %v; the clipboard has %q", restored, taken, err, text)
	}
}

func keepsTextOverUnreadable(t *testing.T) {
	if err := setClipboardText("dictated"); err != nil {
		t.Fatal(err)
	}
	snapshot := &clipboardSnapshot{unreadable: true}
	restored, _, err := snapshot.restore()
	if text, _ := clipboardText(); restored || err == nil || text != "dictated" {
		t.Errorf("restored %v, %v; the clipboard has %q", restored, err, text)
	}
}

// formatEtc and storageMedium are FORMATETC and STGMEDIUM.
type formatEtc struct {
	format uint16
	target uintptr
	aspect uint32
	index  int32
	medium uint32
}

type storageMedium struct {
	kind    uint32
	memory  uintptr
	release uintptr
}

func readClipboard(t *testing.T) {
	const dataObjectGetData, contentAspect, globalMemory = 3, 1, 1
	ownDesktop(t)
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if result, _, _ := procOleInitialize.Call(0); int32(result) < 0 {
		t.Fatal(hresultError("OleInitialize", result))
	}
	defer procOleUninitialize.Call()
	var object *comObject
	if result, _, _ := procOleGetClipboard.Call(uintptr(unsafe.Pointer(&object))); int32(result) < 0 {
		t.Fatal(hresultError("OleGetClipboard", result))
	}
	defer object.release()
	want := formatEtc{format: clipboardUnicodeText, aspect: contentAspect, index: -1, medium: globalMemory}
	var medium storageMedium
	if result := object.call(dataObjectGetData, uintptr(unsafe.Pointer(&want)), uintptr(unsafe.Pointer(&medium))); int32(result) < 0 {
		t.Fatal(hresultError("GetData", result))
	}
	defer procReleaseStgMedium.Call(uintptr(unsafe.Pointer(&medium)))
	size, _, _ := procGlobalSize.Call(medium.memory)
	address, _, _ := procGlobalLock.Call(medium.memory)
	defer procGlobalUnlock.Call(medium.memory)
	text := make([]uint16, size/2+1)
	procRtlMoveMemory.Call(uintptr(unsafe.Pointer(&text[0])), address, size)
	if got := windows.UTF16ToString(text); got != copiedText {
		t.Errorf("the clipboard has %q, want %q", got, copiedText)
	}
	release, err := openClipboard()
	if err != nil {
		t.Fatal(err)
	}
	defer release()
	for format, want := range copied() {
		if got, err := clipboardBytes(format); err != nil || !bytes.HasPrefix(got, want) {
			t.Errorf("format %d has %q, want %q: %v", format, got, want, err)
		}
	}
}

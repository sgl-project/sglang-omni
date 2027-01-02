//go:build windows

package main

import (
	"bufio"
	"bytes"
	"image/jpeg"
	"io"
	"os"
	"runtime"
	"slices"
	"sync/atomic"
	"syscall"
	"testing"
	"time"
	"unsafe"

	"golang.org/x/sys/windows"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// screenTestWindow is a real window with a button and a checkbox, on a thread
// of its own that answers UI Automation. clicked counts the button's clicks.
func screenTestWindow(t *testing.T) (window uintptr, clicked *atomic.Int32, clicks <-chan struct{}) {
	t.Helper()
	clicked = new(atomic.Int32)
	clickedNow := make(chan struct{}, 8)
	proc := func(name string) *windows.LazyProc { return user32.NewProc(name) }
	const (
		command, destroy, close = 0x0111, 0x0002, 0x0010
		buttonID                = 101
		visible, child          = 0x10000000, 0x40000000
		overlapped, topmost     = 0x00CF0000, 0x00000008
		autoCheckbox            = 0x0003
	)
	ready := make(chan uintptr, 1)
	go func() {
		runtime.LockOSThread()
		callback := syscall.NewCallback(func(hwnd, message, wParam, lParam uintptr) uintptr {
			switch {
			case message == command && wParam&0xffff == buttonID && wParam>>16 == 0:
				clicked.Add(1)
				clickedNow <- struct{}{}
			case message == destroy:
				proc("PostQuitMessage").Call(0)
			}
			result, _, _ := proc("DefWindowProcW").Call(hwnd, message, wParam, lParam)
			return result
		})
		module, _, _ := procGetModuleHandle.Call(0)
		className, _ := windows.UTF16PtrFromString("VoxtScreenTest")
		class := struct {
			size, style                        uint32
			proc                               uintptr
			classExtra, windowExtra            int32
			instance, icon, cursor, background uintptr
			menuName, className                *uint16
			smallIcon                          uintptr
		}{proc: callback, instance: module, background: 6, className: className}
		class.size = uint32(unsafe.Sizeof(class))
		proc("RegisterClassExW").Call(uintptr(unsafe.Pointer(&class)))
		create := func(exStyle uintptr, class, text string, style, x, y, w, h, parent, id uintptr) uintptr {
			c, _ := windows.UTF16PtrFromString(class)
			s, _ := windows.UTF16PtrFromString(text)
			hwnd, _, _ := proc("CreateWindowExW").Call(exStyle, uintptr(unsafe.Pointer(c)), uintptr(unsafe.Pointer(s)), style, x, y, w, h, parent, id, module, 0)
			return hwnd
		}
		top := create(topmost, "VoxtScreenTest", "Voxt screen test", overlapped|visible, 300, 300, 480, 260, 0, 0)
		create(0, "BUTTON", "Press me", child|visible, 20, 20, 160, 40, top, buttonID)
		create(0, "BUTTON", "Agree to the terms", child|visible|autoCheckbox, 20, 80, 220, 30, top, 102)
		ready <- top
		var message [48]byte
		for {
			if result, _, _ := proc("GetMessageW").Call(uintptr(unsafe.Pointer(&message[0])), 0, 0, 0); int32(result) <= 0 {
				return
			}
			proc("TranslateMessage").Call(uintptr(unsafe.Pointer(&message[0])))
			proc("DispatchMessageW").Call(uintptr(unsafe.Pointer(&message[0])))
		}
	}()
	window = <-ready
	if window == 0 {
		t.Fatal("no test window")
	}
	t.Cleanup(func() { proc("PostMessageW").Call(window, close, 0, 0) })
	// Windows lets a process take the front only right after input: an Alt
	// press of the helper's own counts.
	for range 20 {
		_ = sendKeyboardEvents([]keyboardEvent{keyEvent(0x12, 0), keyEvent(0x12, keyEventKeyUp)})
		proc("SetForegroundWindow").Call(window)
		if frontComes(func(int) bool { front, _ := frontWindow(); return front == window }, nil) {
			return window, clicked, clickedNow
		}
	}
	t.Skip("the test window could not come to the front")
	return 0, nil, nil
}

// screenTestServer is a helper whose answers a test reads, line by line.
func screenTestServer(t *testing.T) (*helperServer, <-chan proto.Message) {
	t.Helper()
	reader, writer := io.Pipe()
	server := &helperServer{output: bufio.NewWriter(writer), jobs: map[string]*helperJob{}, shutdown: make(chan struct{})}
	events, err := startWindowsEventLoop(nil)
	if err != nil {
		t.Fatal(err)
	}
	automation, err := startAutomationThread()
	if err != nil {
		t.Fatal(err)
	}
	server.events, server.automation = events, automation
	server.screen = newScreenActs(server)
	lines := make(chan proto.Message, 64)
	go func() {
		scanner := bufio.NewScanner(reader)
		scanner.Buffer(make([]byte, 64*1024), proto.MaxLine)
		for scanner.Scan() {
			if m, err := proto.Decode(scanner.Bytes()); err == nil {
				lines <- m
			}
		}
	}()
	t.Cleanup(func() {
		server.screen.close()
		automation.close()
		events.close()
		writer.Close()
	})
	return server, lines
}

// A look of a real window lists its button and checkbox with a picture of the
// display; a target of the button names it; a click goes out only while the
// user's input is watched, and clicks the button.
func TestScreenLookTargetActOnARealWindow(t *testing.T) {
	window, clicked, clicks := screenTestWindow(t)
	server, lines := screenTestServer(t)
	look, err := server.screen.look(proto.ScreenLookParams{Hide: 1, Front: os.Getpid()})
	if err != nil {
		t.Fatal(err)
	}
	press := slices.IndexFunc(look.Controls, func(c proto.ScreenControl) bool { return c.Role == "button" && c.Name == "Press me" })
	box := slices.IndexFunc(look.Controls, func(c proto.ScreenControl) bool { return c.Role == "checkbox" && c.Name == "Agree to the terms" })
	if press < 0 || box < 0 || look.Controls[box].State != "unchecked" {
		t.Fatalf("controls %+v", look.Controls)
	}
	if look.Title != "Voxt screen test" || look.View == "" || look.Window == "" || look.ImageSize[0] != screenImageWidth {
		t.Errorf("look %q %q %q %v", look.Title, look.View, look.Window, look.ImageSize)
	}
	picture, decodeErr := jpeg.Decode(bytes.NewReader(look.JPEG))
	if decodeErr != nil || picture.Bounds().Dx() != look.ImageSize[0] || picture.Bounds().Dy() != look.ImageSize[1] {
		t.Fatalf("picture %v, %v", decodeErr, look.ImageSize)
	}
	r := look.Controls[press].Rect
	if r[2] <= r[0] || r[3] <= r[1] || r[2] > look.Size[0] || r[3] > look.Size[1] {
		t.Errorf("the button's rectangle %v is not on the display %v", r, look.Size)
	}

	if got, err := server.screen.target(proto.ScreenTargetParams{View: "old", Action: proto.ScreenClick, Control: 1}); err != nil || got.Result != proto.ScreenViewChanged {
		t.Errorf("an old view: %+v, %v", got, err)
	}
	target, err := server.screen.target(proto.ScreenTargetParams{View: look.View, Action: proto.ScreenClick, Control: press + 1})
	if err != nil || target.Target == "" || len(target.Labels) == 0 || target.Labels[0] != "Press me" {
		t.Fatalf("target %+v, %v", target, err)
	}
	if err := server.screen.start("act-1", proto.ScreenActParams{Target: target.Target}); err == nil || err.Code != proto.CodeBadRequest {
		t.Fatalf("an act without a watch: %v", err)
	}
	if err := server.screen.watch.set(proto.ScreenWatchParams{On: true, Ignore: 1}); err != nil {
		t.Fatal(err)
	}
	if err := server.screen.start("act-2", proto.ScreenActParams{Target: target.Target}); err != nil {
		t.Fatal(err)
	}
	var result proto.ScreenActResult
	deadline := time.After(10 * time.Second)
	for result.Result == "" {
		select {
		case m := <-lines:
			if m.ID == "act-2" {
				if err := m.DecodeResult(&result); err != nil {
					t.Fatal(err)
				}
			}
		case <-deadline:
			t.Fatal("no answer to the act")
		}
	}
	if result.Result != proto.ScreenDone || result.Via != "mouse" {
		t.Fatalf("act %+v", result)
	}
	select {
	case <-clicks:
	case <-time.After(5 * time.Second):
	}
	if clicked.Load() != 1 {
		t.Fatalf("the button was clicked %d times", clicked.Load())
	}
	// The same target is good for one act only.
	if err := server.screen.start("act-3", proto.ScreenActParams{Target: target.Target}); err != nil {
		t.Fatal(err)
	}
	for result.Result == proto.ScreenDone {
		select {
		case m := <-lines:
			if m.ID == "act-3" {
				result = proto.ScreenActResult{}
				_ = m.DecodeResult(&result)
				if result.Result == "" {
					result.Result = "?"
				}
			}
		case <-time.After(5 * time.Second):
			t.Fatal("no answer to the second act")
		}
	}
	if result.Result != proto.ScreenViewChanged || clicked.Load() != 1 {
		t.Errorf("a second act of one target: %+v, clicked %d", result, clicked.Load())
	}

	// The user's key press (F24: it types nothing) is told once, and no click
	// goes out after it.
	look, err = server.screen.look(proto.ScreenLookParams{Hide: 1, Front: os.Getpid()})
	if err != nil {
		t.Fatal(err)
	}
	target, err = server.screen.target(proto.ScreenTargetParams{View: look.View, Action: proto.ScreenClick, Control: press + 1})
	if err != nil || target.Target == "" {
		t.Fatalf("target %+v, %v", target, err)
	}
	if err := server.screen.watch.set(proto.ScreenWatchParams{On: true, Ignore: 1}); err != nil {
		t.Fatal(err)
	}
	pressKey := func(key uint16) {
		down, up := keyEvent(key, 0), keyEvent(key, keyEventKeyUp)
		down.keyboard.extraInfo, up.keyboard.extraInfo = 0, 0
		if err := sendKeyboardEvents([]keyboardEvent{down, up}); err != nil {
			t.Fatal(err)
		}
	}
	pressKey(0x87)
	told := false
	for !told {
		select {
		case m := <-lines:
			told = m.Method == proto.MethodScreenUserInput
		case <-time.After(5 * time.Second):
			t.Fatal("the user's input was not told")
		}
	}
	if err := server.screen.start("act-4", proto.ScreenActParams{Target: target.Target}); err != nil {
		t.Fatal(err)
	}
	result = proto.ScreenActResult{}
	for result.Result == "" {
		select {
		case m := <-lines:
			if m.ID == "act-4" {
				_ = m.DecodeResult(&result)
			}
		case <-time.After(5 * time.Second):
			t.Fatal("no answer to the act after the user's input")
		}
	}
	if result.Result != proto.ScreenRefused || result.Reason != proto.ScreenUserInput || clicked.Load() != 1 {
		t.Errorf("an act after the user's input: %+v, clicked %d", result, clicked.Load())
	}
	_ = window
}

// A key alone that presses nothing, as Voxt's shortcuts are made of, and input
// of Voxt's or SGLive's own are not the user's input; a key release is not a press.
func TestUserKey(t *testing.T) {
	for _, c := range []struct {
		message uintptr
		key     uint32
		extra   uintptr
		want    bool
	}{
		{windowKeyDown, 0x41, 0, true},
		{windowSystemKeyDown, 0x73, 0, true},
		{windowKeyUp, 0x41, 0, false},
		{windowKeyDown, 0xa5, 0, false}, // Right Alt
		{windowKeyDown, 0x5c, 0, false}, // Right Windows
		{windowKeyDown, 0x41, helperInputMarker, false},
		{windowKeyDown, 0x41, sgliveInputMarker, false},
	} {
		if got := userKey(c.message, lowLevelKeyboardData{virtualKey: c.key, extraInfo: c.extra}); got != c.want {
			t.Errorf("userKey(%#x, %#x, %#x) = %v", c.message, c.key, c.extra, got)
		}
	}
}

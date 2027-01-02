//go:build windows

package main

// screen.look: a picture of the display that the window in front is on, and the
// controls of that window, for a model that works on the screen (the Mac
// helper's ScreenLook). The rules are screen_rules_windows.go's.

import (
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"image"
	"image/jpeg"
	"path/filepath"
	"runtime"
	"strings"
	"time"
	"unsafe"

	"golang.org/x/sys/windows"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

const (
	// Tries while a window slides in, or changes during the look.
	screenLookTries = 10
	screenSlide     = 100 * time.Millisecond
	// Voxt brings an app back right before it asks for the screen, and Windows
	// can take a moment to put it in front.
	screenFrontLate = 200 * time.Millisecond
)

var (
	procScreenGetMonitorInfo        = user32.NewProc("GetMonitorInfoW")
	procScreenMonitorFromWindow     = user32.NewProc("MonitorFromWindow")
	procScreenGetWindowRect         = user32.NewProc("GetWindowRect")
	procScreenGetWindowText         = user32.NewProc("GetWindowTextW")
	procScreenIsIconic              = user32.NewProc("IsIconic")
	procScreenWindowFromPhysicalPt  = user32.NewProc("WindowFromPhysicalPoint")
	procScreenOpenInputDesktop      = user32.NewProc("OpenInputDesktop")
	procScreenCloseDesktop          = user32.NewProc("CloseDesktop")
	procScreenGetUserObjectInfo     = user32.NewProc("GetUserObjectInformationW")
	procScreenGetDC                 = user32.NewProc("GetDC")
	procScreenReleaseDC             = user32.NewProc("ReleaseDC")
	procScreenCreateCompatibleDC    = gdi32.NewProc("CreateCompatibleDC")
	procScreenCreateDIBSection      = gdi32.NewProc("CreateDIBSection")
	procScreenSelectObject          = gdi32.NewProc("SelectObject")
	procScreenDeleteObject          = gdi32.NewProc("DeleteObject")
	procScreenDeleteDC              = gdi32.NewProc("DeleteDC")
	procScreenStretchBlt            = gdi32.NewProc("StretchBlt")
	procScreenSetStretchBltMode     = gdi32.NewProc("SetStretchBltMode")
	procScreenSetBrushOrgEx         = gdi32.NewProc("SetBrushOrgEx")
	procScreenGdiFlush              = gdi32.NewProc("GdiFlush")
	dwmapi                          = windows.NewLazySystemDLL("dwmapi.dll")
	procScreenDwmGetWindowAttribute = dwmapi.NewProc("DwmGetWindowAttribute")
	procScreenGetAncestor           = user32.NewProc("GetAncestor")
)

// screenTarget is what a look shows: the window in front and the display it is on.
type screenTarget struct {
	pid     int
	window  uintptr
	bounds  screenRect
	monitor uintptr
	display screenRect
}

// id is equal only for the same process, window, position and display.
func (t screenTarget) id() string {
	return fmt.Sprintf("%d/%d/%v/%d/%v", t.pid, t.window, t.bounds, t.monitor, t.display)
}

// imageSize is the picture's size in pixels.
func (t screenTarget) imageSize() (int, int) {
	w, h := t.display.right-t.display.left, t.display.bottom-t.display.top
	return screenImageWidth, max(1, int(float64(screenImageWidth)*float64(h)/float64(w)+0.5))
}

// frontWindow is the window in front and its process, or 0.
func frontWindow() (uintptr, int) {
	window, _, _ := procGetForegroundWindow.Call()
	if window == 0 {
		return 0, 0
	}
	var pid uint32
	windows.GetWindowThreadProcessId(windows.HWND(window), &pid)
	return window, int(pid)
}

// currentTarget is the window of pid in front and its display; false while
// another is in front, or the window is on no display (minimized, sliding in,
// or left where an unplugged display was). It needs screenDPI.
func currentTarget(pid int) (screenTarget, bool) {
	window, front := frontWindow()
	if window == 0 || front != pid {
		return screenTarget{}, false
	}
	if iconic, _, _ := procScreenIsIconic.Call(window); iconic != 0 {
		return screenTarget{}, false
	}
	t := screenTarget{pid: pid, window: window}
	// The frame Windows draws, without the invisible border it resizes by.
	const dwmExtendedFrameBounds = 9
	if result, _, _ := procScreenDwmGetWindowAttribute.Call(window, dwmExtendedFrameBounds, uintptr(unsafe.Pointer(&t.bounds)), unsafe.Sizeof(t.bounds)); int32(result) < 0 {
		procScreenGetWindowRect.Call(window, uintptr(unsafe.Pointer(&t.bounds)))
	}
	const monitorDefaultToNull = 0
	t.monitor, _, _ = procScreenMonitorFromWindow.Call(window, monitorDefaultToNull)
	if t.monitor == 0 {
		return screenTarget{}, false
	}
	info := struct {
		size             uint32
		monitor, working screenRect
		flags            uint32
	}{size: 40}
	if ok, _, _ := procScreenGetMonitorInfo.Call(t.monitor, uintptr(unsafe.Pointer(&info))); ok == 0 || info.monitor.empty() {
		return screenTarget{}, false
	}
	t.display = info.monitor
	if !t.bounds.intersects(t.display) {
		return screenTarget{}, false
	}
	return t, true
}

// windowOwnerAt is the process whose window takes a click at a point of the
// screen in pixels, 0 when none does.
func windowOwnerAt(x, y int32) int {
	point := uintptr(uint32(x)) | uintptr(uint32(y))<<32 // a POINT by value
	window, _, _ := procScreenWindowFromPhysicalPt.Call(point)
	if window == 0 {
		return 0
	}
	const rootAncestor = 2
	if root, _, _ := procScreenGetAncestor.Call(window, rootAncestor); root != 0 {
		window = root
	}
	var pid uint32
	windows.GetWindowThreadProcessId(windows.HWND(window), &pid)
	return int(pid)
}

// systemAsks reports whether Windows shows a dialog that only the user may
// answer: the secure desktop of User Account Control, or a credential prompt.
func systemAsks() bool {
	const desktopReadObjects = 0x0001
	desktop, _, _ := procScreenOpenInputDesktop.Call(0, 0, desktopReadObjects)
	if desktop == 0 {
		return true // the secure desktop lets nobody else open it
	}
	defer procScreenCloseDesktop.Call(desktop)
	const objectName = 2
	var name [64]uint16
	var needed uint32
	if ok, _, _ := procScreenGetUserObjectInfo.Call(desktop, objectName, uintptr(unsafe.Pointer(&name[0])), unsafe.Sizeof(name), uintptr(unsafe.Pointer(&needed))); ok != 0 &&
		!strings.EqualFold(windows.UTF16ToString(name[:]), "Default") {
		return true
	}
	if _, pid := frontWindow(); pid != 0 {
		switch strings.ToLower(filepath.Base(processExecutablePath(uint32(pid)))) {
		case "consent.exe", "credentialuibroker.exe":
			return true
		}
	}
	return false
}

func screenRefusal(message, reason string) *proto.Error {
	e := proto.Errorf(proto.CodeInternal, "%s", message)
	if reason != "" {
		e.Data, _ = json.Marshal(map[string]string{"reason": reason})
	}
	return e
}

var systemPromptRefusal = screenRefusal(systemPromptMessage, proto.ScreenSystemPrompt)

// lookRefuses is why the app in front must not be looked at. The list would
// offer Voxt's own buttons.
func lookRefuses(p proto.ScreenLookParams, pid int) *proto.Error {
	switch {
	case pid <= 0:
		return screenRefusal("No app is in front", "")
	case pid == p.Hide:
		return screenRefusal("Voxt itself is in front", "")
	case p.Front != 0 && p.Front != pid:
		return screenRefusal("Another app is in front than the one the user spoke in", proto.ScreenAnotherApp)
	}
	return nil
}

// frontComes waits up to screenFrontLate for an app in front that wanted takes.
func frontComes(wanted func(pid int) bool, goOn func() bool) bool {
	deadline := time.Now().Add(screenFrontLate)
	for {
		if _, pid := frontWindow(); wanted(pid) {
			return true
		}
		if (goOn != nil && !goOn()) || time.Now().After(deadline) {
			return false
		}
		time.Sleep(5 * time.Millisecond)
	}
}

func screenID() string {
	var b [16]byte
	_, _ = rand.Read(b[:])
	return hex.EncodeToString(b[:])
}

// look is one screen.look.
func (s *screenActs) look(p proto.ScreenLookParams) (proto.ScreenLookResult, *proto.Error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var out proto.ScreenLookResult
	var refusal *proto.Error
	screenDPI(func() {
		frontComes(func(pid int) bool { return lookRefuses(p, pid) == nil }, nil)
		for range screenLookTries {
			if systemAsks() {
				refusal = systemPromptRefusal
				return
			}
			_, pid := frontWindow()
			if refusal = lookRefuses(p, pid); refusal != nil {
				return
			}
			target, ok := currentTarget(pid)
			if !ok {
				time.Sleep(screenSlide)
				continue
			}
			start := time.Now()
			title, listed, cut := s.read(target)
			listedIn := time.Since(start)
			picture, err := captureDisplay(target)
			if err != nil {
				s.drop(listed)
				refusal = proto.Errorf(proto.CodeInternal, "The picture of the screen: %v", err)
				return
			}
			// A prompt that came meanwhile can be in the picture.
			if systemAsks() {
				s.drop(listed)
				refusal = systemPromptRefusal
				return
			}
			if after, ok := currentTarget(pid); !ok || after != target {
				s.drop(listed)
				continue
			}
			if len(picture) > screenMaxJPEG {
				s.drop(listed)
				refusal = proto.Errorf(proto.CodeInternal, "The picture of the screen is too large")
				return
			}
			s.server.log("debug", fmt.Sprintf("screen.look: %d controls in %v, with the picture %v%s", len(listed), listedIn.Round(time.Millisecond), time.Since(start).Round(time.Millisecond), map[bool]string{true: ", cut"}[cut]))
			id := screenID()
			s.see(&seenView{id: id, target: target, hide: p.Hide, listed: listed})
			w, h := target.imageSize()
			controls := make([]proto.ScreenControl, len(listed))
			for i, entry := range listed {
				controls[i] = entry.control
			}
			out = proto.ScreenLookResult{
				View: id, Window: target.id(),
				App:       screenOneLine(appForProcess(uint32(pid)).Name, screenMaxName),
				Title:     title,
				Size:      [2]float64{float64(target.display.right - target.display.left), float64(target.display.bottom - target.display.top)},
				ImageSize: [2]int{w, h}, Controls: controls, Cut: cut, JPEG: picture,
			}
			return
		}
		refusal = proto.Errorf(proto.CodeInternal, "The front window is on no display or keeps changing")
	})
	return out, refusal
}

// read lists the controls of target's window on the automation thread.
func (s *screenActs) read(target screenTarget) (title string, listed []listedControl[*comObject], cut bool) {
	var text [screenMaxTitle + 1]uint16
	procScreenGetWindowText.Call(target.window, uintptr(unsafe.Pointer(&text[0])), uintptr(len(text)))
	title = screenOneLine(windows.UTF16ToString(text[:]), screenMaxTitle)
	s.server.automation.call(func(automation *comObject) {
		screenDPI(func() {
			reader, err := newScreenReader(automation)
			if err != nil {
				return
			}
			defer reader.release()
			found, more := reader.candidates(target.window)
			listed, cut = listControls(found, target.display, more)
			kept := map[*comObject]bool{}
			for _, entry := range listed {
				kept[entry.element] = true
			}
			for _, c := range found {
				if !kept[c.element] {
					c.element.release()
				}
			}
		})
	})
	return title, listed, cut
}

// captureDisplay is a JPEG of target's display at screenImageWidth. It needs screenDPI.
func captureDisplay(target screenTarget) ([]byte, error) {
	w, h := target.imageSize()
	d := target.display
	screen, _, _ := procScreenGetDC.Call(0)
	if screen == 0 {
		return nil, fmt.Errorf("no screen device context")
	}
	defer procScreenReleaseDC.Call(0, screen)
	memory, _, _ := procScreenCreateCompatibleDC.Call(screen)
	if memory == 0 {
		return nil, fmt.Errorf("no memory device context")
	}
	defer procScreenDeleteDC.Call(memory)
	header := struct {
		size                        uint32
		width, height               int32
		planes, bits                uint16
		compression, imageSize      uint32
		xPerMeter, yPerMeter        int32
		colorsUsed, colorsImportant uint32
	}{size: 40, width: int32(w), height: -int32(h), planes: 1, bits: 32}
	var pixels unsafe.Pointer
	bitmap, _, _ := procScreenCreateDIBSection.Call(memory, uintptr(unsafe.Pointer(&header)), 0, uintptr(unsafe.Pointer(&pixels)), 0, 0)
	if bitmap == 0 || pixels == nil {
		return nil, fmt.Errorf("no bitmap")
	}
	defer procScreenDeleteObject.Call(bitmap)
	old, _, _ := procScreenSelectObject.Call(memory, bitmap)
	defer procScreenSelectObject.Call(memory, old)
	const halftone, sourceCopy, captureLayered = 4, 0x00CC0020, 0x40000000
	procScreenSetStretchBltMode.Call(memory, halftone)
	procScreenSetBrushOrgEx.Call(memory, 0, 0, 0)
	if ok, _, err := procScreenStretchBlt.Call(memory, 0, 0, uintptr(w), uintptr(h), screen, uintptr(d.left), uintptr(d.top), uintptr(d.right-d.left), uintptr(d.bottom-d.top), sourceCopy|captureLayered); ok == 0 {
		return nil, fmt.Errorf("StretchBlt: %v", err)
	}
	procScreenGdiFlush.Call()
	bgra := unsafe.Slice((*byte)(pixels), w*h*4)
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for i := 0; i < len(bgra); i += 4 {
		img.Pix[i], img.Pix[i+1], img.Pix[i+2], img.Pix[i+3] = bgra[i+2], bgra[i+1], bgra[i], 0xff
	}
	var out bytes.Buffer
	if err := jpeg.Encode(&out, img, &jpeg.Options{Quality: 70}); err != nil {
		return nil, err
	}
	return out.Bytes(), nil
}

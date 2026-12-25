//go:build darwin

package macx

import (
	"sync"
	"unicode/utf16"
	"unsafe"

	"github.com/ebitengine/purego"
	"github.com/ebitengine/purego/objc"
)

var (
	selModifierFlags    = objc.RegisterName("modifierFlags")
	selDefaultPerformer = objc.RegisterName("defaultPerformer")
	selPerformFeedback  = objc.RegisterName("performFeedbackPattern:performanceTime:")
	selStringWithUTF8   = objc.RegisterName("stringWithUTF8String:")
)

func commandDown() bool {
	if load() != nil {
		return false
	}
	const command = 1 << 20 // NSEventModifierFlagCommand
	return objc.Send[uint](class("NSEvent"), selModifierFlags)&command != 0
}

func alignmentTick() {
	if load() != nil {
		return
	}
	const alignment, now = 1, 1 // NSHapticFeedbackPatternAlignment, …PerformanceTimeNow
	pooled(func() {
		class("NSHapticFeedbackManager").Send(selDefaultPerformer).Send(selPerformFeedback, alignment, now)
	})
}

var axText struct {
	once sync.Once
	err  error

	createApplication   func(int32) uintptr
	setMessagingTimeout func(uintptr, float32) int32
	copyAttribute       func(element, name uintptr, value *uintptr) int32
	copyParameterized   func(element, name, parameter uintptr, value *uintptr) int32
	valueCreate         func(kind uint32, value unsafe.Pointer) uintptr
	valueGet            func(value uintptr, kind uint32, to unsafe.Pointer) bool
	release             func(uintptr)
}

func loadAXText() error {
	if err := load(); err != nil {
		return err
	}
	axText.once.Do(func() {
		lib, err := purego.Dlopen("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices", purego.RTLD_GLOBAL|purego.RTLD_NOW)
		if err != nil {
			axText.err = err
			return
		}
		purego.RegisterLibFunc(&axText.createApplication, lib, "AXUIElementCreateApplication")
		purego.RegisterLibFunc(&axText.setMessagingTimeout, lib, "AXUIElementSetMessagingTimeout")
		purego.RegisterLibFunc(&axText.copyAttribute, lib, "AXUIElementCopyAttributeValue")
		purego.RegisterLibFunc(&axText.valueGet, lib, "AXValueGetValue")
		purego.RegisterLibFunc(&axText.release, lib, "CFRelease")
		purego.RegisterLibFunc(&axText.copyParameterized, lib, "AXUIElementCopyParameterizedAttributeValue")
		purego.RegisterLibFunc(&axText.valueCreate, lib, "AXValueCreate")
	})
	return axText.err
}

func textFrame(pid, at int, text string) (frame WindowFrame, ok bool) {
	if pid <= 0 || at < 0 || text == "" || loadAXText() != nil {
		return WindowFrame{}, false
	}
	application := axText.createApplication(int32(pid))
	if application == 0 {
		return WindowFrame{}, false
	}
	defer axText.release(application)
	axText.setMessagingTimeout(application, 0.3)
	pooled(func() {
		name := func(s string) uintptr { return uintptr(class("NSString").Send(selStringWithUTF8, s)) }
		var focused uintptr
		if axText.copyAttribute(application, name("AXFocusedUIElement"), &focused) != 0 || focused == 0 {
			return
		}
		defer axText.release(focused)
		axText.setMessagingTimeout(focused, 0.3)
		const cfRange, cgRect = 4, 3 // kAXValueTypeCFRange, kAXValueTypeCGRect
		span := struct{ at, n int }{at, len(utf16.Encode([]rune(text)))}
		parameter := axText.valueCreate(cfRange, unsafe.Pointer(&span))
		if parameter == 0 {
			return
		}
		defer axText.release(parameter)
		ask := func(attribute string) (uintptr, bool) {
			var value uintptr
			failed := axText.copyParameterized(focused, name(attribute), parameter, &value) != 0
			return value, !failed && value != 0
		}
		there, found := ask("AXStringForRange")
		if !found {
			return
		}
		same := goString(objc.ID(there)) == text
		axText.release(there)
		if !same {
			return // the text moved, or the app changed it
		}
		bounds, found := ask("AXBoundsForRange")
		if !found {
			return
		}
		defer axText.release(bounds)
		var r struct{ x, y, w, h float64 }
		if axText.valueGet(bounds, cgRect, unsafe.Pointer(&r)) && r.w > 0 && r.h > 0 {
			frame, ok = WindowFrame{X: int(r.x), Y: int(r.y), Width: int(r.w + .5), Height: int(r.h + .5)}, true
		}
	})
	return frame, ok
}

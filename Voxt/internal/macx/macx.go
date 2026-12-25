// Package macx is the little macOS glue VoxtNew keeps in Go (purego, no
// cgo), beside the helper's: bringing an app back to the front before a
// paste, when a click on one of VoxtNew's own windows activated
// VoxtNew (plan B of the M0 spike S3; the recording pill avoids it with
// mygo.WindowOptions.NonActivating). macOS 14 activates cooperatively:
// only the active app can hand activation over, so this runs in the app,
// not in the helper. It also reads the system's proxies for the model
// downloads, and encodes and decodes AAC audio files. (The recording's
// cues are actnowkit's sounds package's, settings_sounds.go.) Off macOS it
// does nothing.
//
// Imports: nothing internal.
package macx

import "time"

// App is a running application.
type App struct {
	PID      int
	BundleID string
	Name     string
}

// Activate brings the app with pid to the front and waits, at most wait,
// until it is; it reports whether it got there and how long it took. When
// VoxtNew is the active app it yields activation to the target first.
// runOnMain runs AppKit calls on the main thread (mygo.RunOnMain); call
// Activate from a goroutine, never from the main thread.
func Activate(pid int, wait time.Duration, runOnMain func(func())) (bool, time.Duration) {
	return activate(pid, wait, runOnMain)
}

// Frontmost is the app in front (NSWorkspace); zero off macOS.
func Frontmost() App { return frontmost() }

// MouseButtonDown reports whether a mouse button is held down
// (NSEvent.pressedMouseButtons); false off macOS.
func MouseButtonDown() bool { return mouseButtonDown() }

// CommandDown reports whether ⌘ is held down, in any app
// (NSEvent.modifierFlags); false off macOS.
func CommandDown() bool { return commandDown() }

// AlignmentTick is the light tap of a Force Touch trackpad as what is
// dragged lines up (NSHapticFeedbackManager); nothing without one, or off
// macOS. Main thread.
func AlignmentTick() { alignmentTick() }

// TextFrame is where text, at UTF-16 offset at of the element with the
// keyboard focus in the app pid, is on the screen (origin at the primary
// display's top left). False where the app does not tell, or has another
// text there. It asks the app: not on the main thread.
func TextFrame(pid, at int, text string) (WindowFrame, bool) { return textFrame(pid, at, text) }

// WindowNumber is the window server's number of the NSWindow at handle
// (mygo.Window.NativeHandle), as screencapture -l takes it; 0 off macOS.
// Main thread.
func WindowNumber(handle uintptr) int { return windowNumber(handle) }

// WindowAt is the window server's number of the frontmost visible window,
// of any app, at a point on the screen (origin at the primary display's
// top left); 0 off macOS.
func WindowAt(x, y int) int { return windowAt(x, y) }

// WindowFrame is a window's frame in screen coordinates, with the origin at
// the primary display's top left.
type WindowFrame struct {
	X, Y, Width, Height int
}

// WindowServerFrame is where the window server has the NSWindow at handle
// (mygo.Window.NativeHandle) now: AppKit's own frame trails it while the
// user drags the window. False off macOS. Main thread.
func WindowServerFrame(handle uintptr) (WindowFrame, bool) { return windowServerFrame(handle) }

var (
	focusedWindowFrontmost     = frontmost
	focusedWindowAccessibility = accessibilityFocusedWindowFrame
	focusedWindowServer        = windowServerFocusedWindowFrame
)

func focusedWindowFrame() (WindowFrame, bool) {
	front := focusedWindowFrontmost()
	if front.PID <= 0 {
		return WindowFrame{}, false
	}
	if frame, ok := focusedWindowAccessibility(front.PID); ok {
		return frame, true
	}
	return focusedWindowServer(front.PID)
}

// FocusedWindowFrame returns the front app's focused window's frame, using
// the window server when Accessibility is unavailable. It reports false when
// neither source exposes a suitable window.
func FocusedWindowFrame() (WindowFrame, bool) { return focusedWindowFrame() }

package macx

import (
	"sync"
	"time"

	"golang.org/x/sys/windows"
)

// The calls x/sys/windows has no wrapper for.
var (
	user32                  = windows.NewLazySystemDLL("user32.dll")
	procGetWindow           = user32.NewProc("GetWindow")
	procIsIconic            = user32.NewProc("IsIconic")
	procShowWindow          = user32.NewProc("ShowWindow")
	procSetForegroundWindow = user32.NewProc("SetForegroundWindow")
)

const (
	gwOwner   = 4 // GW_OWNER
	swRestore = 9 // SW_RESTORE
)

// activate brings pid's window to the front on Windows. A click on one of
// Voxt's own windows makes Voxt the foreground app, which Windows lets hand
// the foreground over: the window is the top one of pid, visible and owned
// by none, as Alt+Tab would show it (the topmost in z-order comes first).
// runOnMain is not needed: SetForegroundWindow takes any thread.
func activate(pid int, wait time.Duration, _ func(func())) (bool, time.Duration) {
	start := time.Now()
	if pid <= 0 {
		return false, 0
	}
	window := topWindow(uint32(pid))
	if window == 0 {
		return false, time.Since(start)
	}
	if minimized, _, _ := procIsIconic.Call(uintptr(window)); minimized != 0 {
		_, _, _ = procShowWindow.Call(uintptr(window), swRestore)
	}
	_, _, _ = procSetForegroundWindow.Call(uintptr(window))
	for {
		if foregroundPID() == uint32(pid) {
			return true, time.Since(start)
		}
		if time.Since(start) >= wait {
			return false, time.Since(start)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

// topWindow is pid's window that Alt+Tab would show first. EnumWindows
// calls back through one callback made once: Go never frees a callback, and
// a process can make about 2000.
func topWindow(pid uint32) windows.HWND {
	topSearch.Lock()
	defer topSearch.Unlock()
	topSearch.pid, topSearch.found = pid, 0
	_ = windows.EnumWindows(topCallback(), nil) // an error means the callback stopped it
	return topSearch.found
}

var topSearch struct {
	sync.Mutex
	pid   uint32
	found windows.HWND
}

var topCallback = sync.OnceValue(func() uintptr {
	return windows.NewCallback(func(window windows.HWND, _ uintptr) uintptr {
		var owner uint32
		_, _ = windows.GetWindowThreadProcessId(window, &owner)
		if owner != topSearch.pid || !windows.IsWindowVisible(window) {
			return 1
		}
		if parent, _, _ := procGetWindow.Call(uintptr(window), gwOwner); parent != 0 {
			return 1
		}
		topSearch.found = window
		return 0
	})
})

func foregroundPID() uint32 {
	var pid uint32
	_, _ = windows.GetWindowThreadProcessId(windows.GetForegroundWindow(), &pid)
	return pid
}

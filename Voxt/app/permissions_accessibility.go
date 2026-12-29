package main

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"strconv"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/permission"
)

// On macOS 27.3 AXIsProcessTrusted can stay true in both long-lived
// processes after revocation. A fresh copy of the same executable reads
// the current grant. It exits before opening a window, library or helper.
const (
	accessibilityCheckArg = "--check-accessibility"
	accessibilityInterval = 3 * time.Second
)

func printAccessibilityStatus() {
	fmt.Print(permission.Native().AccessibilityTrusted())
}

func freshAccessibility() (bool, error) {
	bin, err := os.Executable()
	if err != nil {
		return false, err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, bin, accessibilityCheckArg).Output()
	if err != nil {
		return false, err
	}
	return strconv.ParseBool(string(out))
}

type accessibilityWatch struct {
	probe              func() (bool, error)
	generation         uint64
	watching, checking bool
	reported, revoked  bool
}

// A stale positive reply must not undo a revocation on the next focus
// change, permission request or helper notification.
func (a *app) reportAccessibility(trusted bool) {
	w := &a.accessWatch
	// A revoke and re-grant can both arrive before a probe finishes.
	if w.reported != trusted {
		w.reported = trusted
		w.generation++
	}
	a.perms.access = trusted && !w.revoked
	if trusted && w.revoked && !w.watching {
		a.verifyAccessibility()
	}
}

func (a *app) verifyAccessibility() {
	w := &a.accessWatch
	if w.probe == nil || w.checking || !w.reported || a.quitting {
		return
	}
	if a.accessGuide == nil && a.win != nil && (!a.win.IsVisible() || a.win.IsMinimized()) {
		return
	}
	w.checking = true
	probe, generation := w.probe, w.generation
	a.async(func() {
		granted, err := probe()
		a.post(func() {
			w.checking = false
			if w.generation != generation {
				// A new grant could not start its own check while this one ran.
				if w.revoked && !w.watching {
					a.verifyAccessibility()
				}
			} else if err == nil && !a.quitting {
				w.revoked = !granted
				a.perms.access = granted
			}
		})
	})
}

func (a *app) watchAccessibility() {
	w := &a.accessWatch
	a.verifyAccessibility()
	if w.probe == nil || w.watching {
		return
	}
	w.watching = true
	a.later(accessibilityInterval, a.accessibilityTick)
}

func (a *app) accessibilityTick() {
	setup := a.ob.open && a.ob.step == obPermissions
	settings := a.settingsOpen && a.setRouter.Path() == "/permissions"
	if a.quitting || (!setup && !settings && a.accessGuide == nil) {
		a.accessWatch.watching = false
		return
	}
	a.verifyAccessibility()
	a.later(accessibilityInterval, a.accessibilityTick)
}

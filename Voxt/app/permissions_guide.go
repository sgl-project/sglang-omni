package main

import (
	"os"
	"path/filepath"
	"runtime"
	"time"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/transfer"
	"github.com/sgl-project/sglang-omni/Voxt/internal/macx"
	"golang.org/x/mod/semver"
)

type accessibilityGuide struct {
	win     *mygo.Window
	started time.Time
	content mygo.Content
}

// macOS 27.3 removed drops on Privacy & Security lists.
func accessibilitySupportsDrag(productVersion string) bool {
	v := "v" + productVersion
	return semver.IsValid(v) && semver.Compare(v, "v27.3") < 0
}

func accessibilityDrag(resources string) (transfer.Data, bool) {
	bundle := filepath.Dir(filepath.Dir(resources))
	if filepath.Ext(bundle) != ".app" || resources != filepath.Join(bundle, "Contents", "Resources") {
		return transfer.Data{}, false
	}
	data, err := transfer.FileData(bundle)
	return data, err == nil
}

// Unbundled builds still use the system prompt. Never offer a helper or
// another installed copy of Voxt as the drag source.
func (a *app) startAccessibilityGuide() bool {
	if runtime.GOOS != "darwin" || a.win == nil || a.perms.access {
		return false
	}
	resources, err := mygo.App.Path(mygo.PathResources)
	if err != nil {
		return false
	}
	data, ok := accessibilityDrag(resources)
	if !ok {
		return false
	}
	a.closeAccessibilityGuide()
	a.perms.systemAudioOpened = false
	g := &accessibilityGuide{started: time.Now()}
	a.accessGuide = g
	openExternal(privacyAccessibility)
	a.async(func() {
		encoded, _ := os.ReadFile(filepath.Join(resources, "icon.png")) // microphone fallback
		content := accessibilityGuideContent(data, encoded, accessibilitySupportsDrag(macOSProductVersion()), func() {
			a.post(func() {
				if a.accessGuide == g {
					a.closeAccessibilityGuide()
				}
			})
		})
		a.post(func() {
			g.content = content
			a.syncAccessibilityGuide(g)
		})
	})
	return true
}

func (a *app) closeAccessibilityGuide() {
	if g := a.accessGuide; g != nil {
		a.accessGuide = nil
		if g.win != nil {
			g.win.Destroy()
		}
	}
}

func (a *app) syncAccessibilityGuide(g *accessibilityGuide) {
	if a.accessGuide != g {
		return
	}
	elapsed := time.Since(g.started)
	if a.perms.access || elapsed >= 2*time.Minute {
		a.closeAccessibilityGuide()
		return
	}
	if front := macx.Frontmost(); front.BundleID == "com.apple.systempreferences" {
		window, ok := macx.LargestWindowFrame(front.PID)
		area := overlayPointerDisplay().WorkArea
		if ok {
			area = mygo.Screen.DisplayMatching(mygo.Rectangle(window)).WorkArea
		}
		frame := accessibilityGuideFrame(area, mygo.Rectangle(window))
		if g.win == nil {
			opts := floatingWindowOptions("Voxt", frame.Width, frame.Height, g.content)
			opts.HoverWhileInactive = true
			g.win = mygo.NewWindow(opts)
			showFloating(g.win, frame.X, frame.Y)
		} else if !macx.MouseButtonDown() && g.win.ContentBounds() != frame {
			g.win.SetContentBounds(frame)
		}
	} else if g.win != nil || elapsed > 8*time.Second {
		a.closeAccessibilityGuide()
		return
	}
	// A successful drop only adds the app. Wait for the user's switch,
	// with at most one permission read in flight.
	a.later(500*time.Millisecond, func() {
		if a.accessGuide == g {
			a.recheckPermissionsThen(func() { a.syncAccessibilityGuide(g) })
		}
	})
}

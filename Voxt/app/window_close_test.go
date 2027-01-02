package main

import (
	"slices"
	"testing"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// fakeWindow is the main window in a test. Close runs the close listeners as
// the window does; a listener that prevents the close keeps the window open.
// A close that goes through is recorded, not run: its OnClosed quits the app.
type fakeWindow struct {
	focused bool
	visible bool
	closed  bool
	onClose []func(*mygo.CloseEvent)
}

func (w *fakeWindow) Show()           { w.visible = true }
func (w *fakeWindow) Focus()          { w.focused = true }
func (w *fakeWindow) Hide()           { w.visible = false }
func (w *fakeWindow) IsVisible() bool { return w.visible }

func (w *fakeWindow) OnClose(fn func(*mygo.CloseEvent)) func() {
	w.onClose = append(w.onClose, fn)
	return func() {}
}

func (w *fakeWindow) OnClosed(func()) func() { return func() {} }
func (w *fakeWindow) OnBlur(func()) func()   { return func() {} }

func (w *fakeWindow) Close() {
	e := &mygo.CloseEvent{}
	for _, fn := range w.onClose {
		fn(e)
	}
	w.closed = !e.DefaultPrevented()
}

// findMenuItem finds the item with the label, in its submenus too.
func findMenuItem(items []*mygo.MenuItem, label string) *mygo.MenuItem {
	for _, it := range items {
		if it.Label == label {
			return it
		}
		if found := findMenuItem(it.Submenu, label); found != nil {
			return found
		}
	}
	return nil
}

// newMenuApp is a test app with a menu bar. Its hotkeys and the Dock menu need
// MyGo's main loop, which tests lack, so the Dock menu goes nowhere and the
// cleanup turns the menu off before the app quits.
func newMenuApp(t *testing.T) *app {
	a, _, _ := newTestApp(t)
	oldSetDockMenu := setDockMenu
	setDockMenu = func(*mygo.Menu) {}
	t.Cleanup(func() { a.tray, a.hasMenu, setDockMenu = nil, false, oldSetDockMenu }) // runs before a.quit
	a.hasMenu = true                                                                  // buildMenu sets the menu only in the running app
	return a
}

// TestCloseWindowMenu: ⌘W closes the window (Window → Close Window), ⌘Q quits.
func TestCloseWindowMenu(t *testing.T) {
	a := newMenuApp(t)
	a.buildMenu()
	for label, acc := range map[string]string{"Close Window": "CmdOrCtrl+W", "Quit Voxt": "CmdOrCtrl+Q"} {
		it := findMenuItem(mygo.App.Menu().Items(), label)
		if it == nil {
			t.Errorf("no %q in the menu", label)
		} else if it.Accelerator != acc {
			t.Errorf("%q has %q, want %q", label, it.Accelerator, acc)
		}
	}
}

// TestHiddenMeetingsLeaveStartMenus: hiding Meetings removes its start
// actions without taking away the active meeting's stop action (#4224).
func TestHiddenMeetingsLeaveStartMenus(t *testing.T) {
	a := newMenuApp(t)
	a.hotkeys.Installed = true // the helper owns the keys; no Carbon registration in this test
	trayHas := func(label string) bool {
		return slices.ContainsFunc(a.trayItems(), func(item *mygo.MenuItem) bool { return item.Label == label })
	}
	appHasStart := func() bool { return findMenuItem(mygo.App.Menu().Items(), "Start meeting") != nil }

	a.buildMenu()
	if !appHasStart() || !trayHas("Start meeting") {
		t.Fatal("a visible Meetings feature has no start action")
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.Hidden = []string{settings.HideMeetings} })
	if appHasStart() || trayHas("Start meeting") {
		t.Fatal("hidden Meetings still offers a start action")
	}

	a.meetSnap.ID, a.meetSnap.State = "m1", meeting.StateRecording
	if !trayHas("Stop and save    0:00") {
		t.Fatal("hiding Meetings removes the active meeting's stop action")
	}
	a.meetSnap.State = meeting.StateIdle
	a.updateSettings(func(s *settings.Settings) { s.Features.Hidden = nil })
	if !appHasStart() || !trayHas("Start meeting") {
		t.Fatal("showing Meetings does not restore its start actions")
	}
}

// TestGoMenuLeavesOutHiddenPages: the Go menu lists a feature's page only
// while the feature is shown, as the sidebar and ⌘K do. The settings-change
// path rebuilds it without a restart.
func TestGoMenuLeavesOutHiddenPages(t *testing.T) {
	a := newMenuApp(t)
	a.hotkeys.Installed = true // keep this test off MyGo's Carbon main loop
	goMenu := func() []*mygo.MenuItem {
		return findMenuItem(mygo.App.Menu().Items(), "Go").Submenu
	}
	a.buildMenu()
	if findMenuItem(goMenu(), "Meetings") == nil {
		t.Fatal("Meetings is shown and not in the Go menu")
	}
	oldPreferences := a.prefs
	newPreferences := oldPreferences
	newPreferences.Features.Hidden = []string{settings.HideMeetings}
	a.settingsChanged(oldPreferences, newPreferences)
	items := goMenu()
	if findMenuItem(items, "Meetings") != nil {
		t.Error("the Go menu lists the hidden Meetings")
	}
	if findMenuItem(items, "Notes") == nil {
		t.Error("the Go menu lost Notes")
	}
	oldPreferences = newPreferences
	newPreferences = oldPreferences
	newPreferences.Features.Hidden = nil
	a.settingsChanged(oldPreferences, newPreferences)
	if findMenuItem(goMenu(), "Meetings") == nil {
		t.Error("the Go menu did not restore Meetings")
	}
}

// TestCloseWindowKeepsRunning: ⌘W hides the window and VoxtNew keeps running
// (the menu bar icon is there); opening VoxtNew again shows the window.
func TestCloseWindowKeepsRunning(t *testing.T) {
	a := newMenuApp(t)
	w := &fakeWindow{visible: true}
	a.life = w
	a.tray = &mygo.Tray{} // the menu bar icon: only that it exists counts
	a.connectWindowLife()
	a.buildMenu()
	it := findMenuItem(mygo.App.Menu().Items(), "Close Window")
	if it == nil {
		t.Fatal("no Close Window item: ⌘W does nothing")
	}
	it.Click(it, nil)
	if w.IsVisible() || w.closed {
		t.Fatalf("after ⌘W: visible %v, closed %v; want hidden and not closed", w.IsVisible(), w.closed)
	}
	a.reopenWindow() // what the Dock icon does (App.OnActivate)
	if !w.IsVisible() {
		t.Error("the window did not come back")
	}
}

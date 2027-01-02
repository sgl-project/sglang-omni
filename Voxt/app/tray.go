package main

// The menu bar icon (AudioSmith's dictation tray, for
// VoxtNew): Start transcribing, Paste the last result, the microphones
// (a click puts one first in Settings → Audio's list), the last three
// results (a click copies one), Open VoxtNew, Settings, Quit. With
// Settings → General → "Keep running when the window closes", closing
// the window hides it, so the shortcuts keep working; the Dock icon or
// the menu brings it back. Start transcribing records for the app in
// front (as the shortcut does) and turns into Stop while a session runs;
// the icon (Voxt's microphone) shows a recording dot meanwhile.

import (
	"context"
	"strings"
	"time"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/transfer"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/trayicon"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

// trayState is the menu bar icon.
type trayState struct {
	tray     *mygo.Tray
	trayLive bool     // the icon shows the recording one
	quitting bool     // Quit was chosen: closing the window must not hide it
	recent   []string // the last results, newest first (trayRecentN at most)
	// seq numbers the reads, so that only the last one lands: a stale
	// read finishing later must not revive deleted entries.
	seq int
	// copyText puts text on the clipboard (mygo.Clipboard); tests record.
	copyText func(string) error
	// life is the main window as the window life uses it: a.win, or a fake in tests.
	life lifeWindow
}

// trayRecentN is how many results the menu lists (each as wide as
// uitext.TrayRecentWidth); trayTipRunes how much of one the tooltip shows.
const (
	trayRecentN  = 3
	trayTipRunes = 400
)

// openTray makes the menu bar icon when the settings want one; it runs in
// App.WhenReady.
func (a *app) openTray() { a.applyTray() }

// applyTray shows or removes the icon as Settings → General says.
func (a *app) applyTray() {
	if !a.hasMenu {
		return
	}
	if !a.prefs.General.MenuBar {
		a.closeTray()
		a.buildTrayMenu() // the Dock menu uses the conversations already read
		a.loadTrayRecent()
		return
	}
	if a.tray != nil {
		a.buildTrayMenu()
		return
	}
	live := a.trayShowsRecording()
	// The star-free microphone is a 36 px template image shown 18 pt tall;
	// while recording it has a dot.
	t, err := mygo.NewTray(mygo.TrayOptions{Icon: trayicon.Icon(live), IconIsTemplate: true, ToolTip: a.trayToolTip()})
	if err != nil {
		a.toast(i18n.Platform("Could not create the menu bar icon: %v", "Could not create the tray icon: %v", err))
		return
	}
	a.tray, a.trayLive = t, live
	a.buildTrayMenu()
	a.loadTrayRecent()
}

func (a *app) closeTray() {
	if a.tray != nil {
		a.tray.Destroy()
		a.tray = nil
	}
}

// loadTrayRecent reads the last results from the history for the menu,
// then builds it again; at start and after the history changed.
func (a *app) loadTrayRecent() {
	if a.tray == nil && a.win != nil && (a.prefs.General.MenuBar || !a.hasMenu) {
		return // neither a menu bar menu nor the Dock fallback can show them
	}
	keepHistory, now := a.prefs.Privacy.KeepHistory, time.Now()
	if !keepHistory {
		a.reopen = nil
		a.buildTrayMenu()
	}
	a.trayState.seq++
	seq := a.trayState.seq
	h := a.lib.store.History()
	a.async(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		es, err := h.List(ctx, store.HistoryQuery{Limit: 20})
		if err != nil {
			return
		}
		var reopen []reopenConversation
		if keepHistory {
			entries, err := h.List(ctx, store.HistoryQuery{Finished: true, After: now.Add(-reopenCardMaxAge)})
			if err == nil {
				reopen = reopenConversations(entries, now)
			}
		}
		a.post(func() {
			if seq != a.trayState.seq {
				return // a newer read is on its way
			}
			a.recent = uitext.RecentResults(es, trayRecentN)
			a.reopen = reopen
			a.buildTrayMenu()
		})
	})
}

// trayTip is a result as its item's tooltip shows it: whole, unless very
// long.
func trayTip(text string) string {
	text = strings.TrimSpace(text)
	if r := []rune(text); len(r) > trayTipRunes {
		return strings.TrimSpace(string(r[:trayTipRunes])) + "…"
	}
	return text
}

// setDockMenu is MyGo's; tests replace it (it waits for the main loop).
var setDockMenu = mygo.App.Dock.SetMenu

// buildTrayMenu builds the icon's menu in the current language, and
// shows the recording icon while a session runs.
func (a *app) buildTrayMenu() {
	if a.hasMenu {
		// The Dock icon's menu lists the sessions and the cards to reopen
		// too, menu bar icon or not (wall 144: people right-click the Dock).
		act := func(fn func()) func(*mygo.MenuItem, *mygo.Window) {
			return func(*mygo.MenuItem, *mygo.Window) { a.post(fn) }
		}
		items := a.sessionsMenu(act)
		if reopen := a.reopenMenu(act); len(reopen) > 0 {
			if len(items) > 0 {
				items = append(items, mygo.Separator())
			}
			items = append(items, reopen...)
		}
		var menu *mygo.Menu
		if len(items) > 0 {
			menu = mygo.NewMenu(items)
		}
		setDockMenu(menu)
	}
	if a.tray == nil {
		return
	}
	live := a.trayShowsRecording()
	if live != a.trayLive {
		if a.tray.SetIcon(trayicon.Icon(live), true) == nil {
			a.trayLive = live
		}
	}
	a.tray.SetToolTip(a.trayToolTip())
	a.tray.SetMenu(mygo.NewMenu(a.trayItems()))
}

// trayShowsRecording is whether the menu bar icon uses the recording dot.
func (a *app) trayShowsRecording() bool {
	return a.sess.State.Live() || a.meetingActive()
}

func (a *app) trayToolTip() string {
	if a.meetingActive() {
		if a.meetSnap.State == meeting.StatePaused {
			return i18n.T("Meeting paused")
		}
		return i18n.T("Meeting in progress")
	}
	if a.sess.State.Live() {
		return i18n.T("Transcribing")
	}
	return "Voxt"
}

// trayItems are the menu's items.
func (a *app) trayItems() []*mygo.MenuItem {
	act := func(fn func()) func(*mygo.MenuItem, *mygo.Window) {
		return func(*mygo.MenuItem, *mygo.Window) { a.post(fn) }
	}
	f := a.prefs.Features
	start := i18n.T("Start transcribing")
	if a.sess.State.Live() {
		start = i18n.T("Stop transcribing")
	}
	if len(f.Transcribe.Hotkeys) > 0 {
		start += "    " + uitext.HotkeyGlyphs(f.Transcribe.Hotkeys[0].Keys)
	}
	var items []*mygo.MenuItem
	if a.bundleUpdated {
		label := i18n.T("Restart Voxt to update")
		if v := a.updPrefs.InstalledVersion; v != "" {
			label = i18n.T("Restart Voxt to update (%s)", v)
		}
		items = append(items,
			&mygo.MenuItem{Label: label, Click: act(a.relaunch)},
			mygo.Separator(),
		)
	} else if v := a.availableUpdateVersion(); v != "" {
		items = append(items,
			&mygo.MenuItem{Label: i18n.T("Update available (%s)…", v), Click: act(a.checkForUpdates)},
			mygo.Separator(),
		)
	}
	items = append(items,
		&mygo.MenuItem{Label: start, Click: act(a.toggleTranscribe)},
		&mygo.MenuItem{Label: i18n.T("Paste the last result") + "    " + uitext.HotkeyGlyphs(f.PasteLast.Keys), Click: act(func() { a.pasteLast(a.front) })},
		&mygo.MenuItem{Label: i18n.T("Microphone"), Submenu: a.trayMicrophones(act)},
	)
	if sessions := a.sessionsMenu(act); len(sessions) > 0 {
		items = append(items, mygo.Separator())
		items = append(items, sessions...)
	}
	if reopen := a.reopenMenu(act); len(reopen) > 0 {
		items = append(items, mygo.Separator())
		items = append(items, reopen...)
	}
	if !f.IsHidden(settings.HideMeetings) || a.meetingActive() {
		mt := i18n.T("Start meeting")
		if a.meetingActive() {
			mt = i18n.T("Stop and save") + "    " + formatMeetingOverlayElapsed(a.meetSnap.Elapsed)
		}
		if a.meetingStopped() {
			mt = i18n.T("Continue recording")
		}
		items = append(items, &mygo.MenuItem{Label: mt, Click: act(func() {
			if a.meetingStopped() {
				a.keepMeetingRecording()
			} else if a.meetingActive() {
				a.requestMeetingFinish()
			} else {
				a.startMeeting()
			}
		})})
	}
	if f.SGLive.On && sgliveShipped() {
		item := &mygo.MenuItem{Label: i18n.T("Open SGLive"), Click: act(func() { a.openSGLive(false) })}
		if phase := a.sgliveNow().Phase; phase == sgliveStarting || phase == sgliveOpen {
			item = &mygo.MenuItem{Label: i18n.T("Close SGLive"), Click: act(a.closeSGLive)}
		}
		items = append(items, item)
		if a.canUseMeetingVoice() {
			items = append(items, &mygo.MenuItem{
				Label: i18n.T("System audio control"),
				ToolTip: i18n.Platform("Say “SGLive” followed by a request. Review each request on this Mac before sending it.",
					"Say “SGLive” followed by a request. Review each request on this PC before sending it."),
				Type: mygo.MenuItemCheckbox, Checked: a.meetingVoice != nil, Click: act(a.toggleMeetingVoice),
			})
		}
	}
	if len(a.recent) > 0 {
		items = append(items, mygo.Separator(), &mygo.MenuItem{Label: i18n.T("Recent results"), Disabled: true})
		for _, text := range a.recent {
			items = append(items, &mygo.MenuItem{Label: i18n.T("Copy: %s", uitext.TrayLabel(text)), ToolTip: trayTip(text), Click: act(func() { a.copyRecent(text, true) })})
		}
	}
	items = append(items,
		mygo.Separator(),
		&mygo.MenuItem{Label: i18n.T("Open Voxt"), Click: act(a.showMainWindow)},
		&mygo.MenuItem{Label: i18n.T("Settings…"), Click: act(func() { a.showMainWindow(); a.navigate("/settings") })},
	)
	items = append(items, a.updateMenuItems(act)...) // updates.go
	return append(items,
		mygo.Separator(),
		&mygo.MenuItem{Label: i18n.T("Quit Voxt"), Click: act(func() { a.quitting = true; mygo.App.Quit() })},
	)
}

// trayMicrophones are the Microphone submenu's items: the inputs the
// helper listed last, the one a recording would use checked.
func (a *app) trayMicrophones(act func(func()) func(*mygo.MenuItem, *mygo.Window)) []*mygo.MenuItem {
	if len(a.audio.devices) == 0 {
		return []*mygo.MenuItem{{Label: i18n.T("No microphone available"), Disabled: true}}
	}
	inUse := deviceInUse(a.prefs.Audio.Devices, a.audio.devices)
	var items []*mygo.MenuItem
	for _, d := range a.audio.devices {
		items = append(items, &mygo.MenuItem{Label: d.Name, Type: mygo.MenuItemRadio, Checked: d.ID == inUse, Click: act(func() { a.useDevice(d) })})
	}
	return items
}

// copyRecent copies a recent result (a session's end, the menu bar);
// a pick in the menu bar confirms the copy, a session's copy stays
// silent (session_link.go shows its own notice).
func (a *app) copyRecent(text string, confirm bool) {
	cp := a.copyText
	if cp == nil {
		cp = func(s string) error { return mygo.Clipboard.Write(transfer.TextData(s)) }
	}
	if err := cp(text); err != nil {
		a.toast(i18n.T("Could not copy: %v", err))
		return
	}
	if confirm {
		a.toast(i18n.T("Copied"))
	}
}

// showMainWindow brings the main window back (it may be hidden in the
// menu bar).
func (a *app) showMainWindow() {
	if a.life != nil {
		a.life.Show()
	}
}

// connectWindowLife keeps VoxtNew in the menu bar when its window closes
// (the setting, while the menu bar icon shows), and quits otherwise; it
// reads the permissions again whenever VoxtNew comes to the front
// (System Settings may have changed them).
func (a *app) connectWindowLife() {
	if a.life == nil {
		return
	}
	a.life.OnClose(a.windowClosing)
	a.life.OnClosed(func() { mygo.App.Quit() })
	a.life.OnBlur(func() { a.post(a.stopKeys) }) // hidden and closed too
	mygo.App.OnActivate(func(bool) { a.reopenWindow() })
	mygo.App.OnBeforeQuit(func(*mygo.QuitEvent) { a.quitting = true })
	mygo.App.OnDidBecomeActive(func() {
		a.post(a.recheckPermissions)
		a.post(a.backFromSystemSettings)
		a.post(a.familyActivated) // family.go: the family's files again (notifications are hints)
		a.post(a.checkAnnouncements)
	})
}

// lifeWindow is the main window as the window life uses it: a.win, or a
// fake in tests.
type lifeWindow interface {
	Show()
	Focus()
	Hide()
	Close()
	IsVisible() bool
	OnClose(fn func(*mygo.CloseEvent)) (off func())
	OnClosed(fn func()) (off func())
	OnBlur(fn func()) (off func())
}

// windowClosing runs when the red × or ⌘W closes the window: with the
// setting and the menu bar icon, the window hides and VoxtNew keeps running.
func (a *app) windowClosing(e *mygo.CloseEvent) {
	if a.prefs.General.CloseToTray && !a.quitting && a.tray != nil {
		e.PreventDefault()
		a.life.Hide()
	}
}

// closeWindow is ⌘W (the Window menu): it closes the window as the red ×
// does, so windowClosing decides.
func (a *app) closeWindow() {
	if a.life != nil {
		a.life.Close()
	}
}

// reopenWindow shows the window again when VoxtNew is opened (the Dock icon,
// or the menu bar).
func (a *app) reopenWindow() {
	if !a.life.IsVisible() {
		a.life.Show()
	}
}

// setActivationPolicy is MyGo's; tests replace it. Before App.Run it sets
// the policy the app launches with.
var setActivationPolicy = mygo.App.SetActivationPolicy

// setDockShown shows VoxtNew in the Dock or leaves it out (an accessory
// app); tests replace it.
var setDockShown = func(a *app, shown bool) {
	p := mygo.ActivationPolicyAccessory
	if shown {
		p = mygo.ActivationPolicyRegular
	}
	setActivationPolicy(p)
	if !shown && a.hasMenu && a.life.IsVisible() {
		mygo.App.Focus() // macOS deactivates an app that turns accessory: its window stays in front
	}
}

// applyDock puts VoxtNew in the Dock or not, as the settings say.
func (a *app) applyDock() { setDockShown(a, !a.prefs.General.HideDock) }

func meetingCommandDialog(command, speaker string) mygo.MessageOptions {
	detail := i18n.Platform("This came from system audio. SGLive may share your screen with the configured model and control this Mac. Busy tasks will not be interrupted.",
		"This came from system audio. SGLive may share your screen with the configured model and control this PC. Busy tasks will not be interrupted.")
	if meeting.IsNumberedSpeaker(speaker) {
		detail += "\n" + i18n.T("Estimated speaker %s (identity not verified)", speaker[1:])
	}
	detail += "\n" + i18n.T("This request expires 10 seconds after the speaker finishes.")
	return mygo.MessageOptions{
		Type: mygo.MessageWarning, Title: "Voxt",
		Message:       i18n.T("Send this system audio request to SGLive?"),
		Detail:        detail + "\n\n" + command,
		Buttons:       []string{i18n.T("Cancel"), i18n.T("Send to SGLive")},
		DefaultButton: 0, CancelButton: 0,
	}
}

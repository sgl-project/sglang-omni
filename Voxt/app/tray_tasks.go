package main

import (
	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

// The Dock and menu bar share the same entry even when the capsule is off.
// Keep live work ahead of recent results. A stale click must not open a
// different conversation after the order changes.
func (a *app) backgroundTaskMenu(act func(func()) func(*mygo.MenuItem, *mygo.Window)) []*mygo.MenuItem {
	if !a.prefs.Features.TasksOn {
		return nil
	}
	var rows []*mygo.MenuItem
	disabled := a.sess.State.Live() || a.tasks.sending
	for _, busy := range []bool{true, false} {
		recent := 0
		for _, item := range a.tasks.items {
			if item.sglive || item.snap.State.Busy() != busy {
				continue
			}
			if !busy && recent >= trayRecentN {
				break
			}
			recent++
			id := item.id
			status, _ := taskStatus(i18n.CurrentTranslator(), item.visibleSnapshot())
			label := status
			if title := uitext.TrayLabel(oneLine(item.title())); title != "" && !item.private && a.prefs.Privacy.KeepHistory {
				label += " · " + title
			}
			rows = append(rows, &mygo.MenuItem{Label: label, Disabled: disabled, Click: act(func() {
				if a.task(id) == nil || !a.prefs.Features.TasksOn || a.tasks.sending || a.sess.State.Live() {
					return
				}
				a.panel.include(id)
				a.panelShowTask(id)
				a.pruneTaskResults()
			})})
		}
	}
	if len(rows) > 0 {
		rows = append(rows, mygo.Separator())
	}
	rows = append(rows, &mygo.MenuItem{Label: i18n.T("All tasks…"), Disabled: disabled, Click: act(func() {
		if a.prefs.Features.TasksOn && !a.sess.State.Live() && !a.tasks.sending {
			a.panelOpenMain()
		}
	})})
	return []*mygo.MenuItem{{Label: i18n.T("Background tasks"), Submenu: rows}}
}

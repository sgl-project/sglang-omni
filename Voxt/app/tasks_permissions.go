package main

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// One taskItem owns this state from the start of a turn until it rests.
// Keep refusals even if the file check was still in flight.
type taskPermissions struct {
	mode            string
	browser         string
	browserAnswered string
	grants          map[harness.FilePermission]bool
	denied          map[string]bool
}

func (p taskPermissions) allows(file harness.FilePermission, create bool) bool {
	return file.Path != "" && !p.denied[file.Path] && (p.grants[file] || p.mode == settings.TaskAll || p.mode == settings.TaskCritical && create)
}

func (p *taskPermissions) deny(step harness.Step) {
	if p.denied == nil {
		p.denied = make(map[string]bool)
	}
	p.denied[stepArgs(step).FilePath] = true
}

func (a *app) allowTaskFile(id, ask string) {
	item := a.task(id)
	if item == nil || item.run == nil || item.sglive || item.snap.State != harness.Asking {
		return
	}
	check := item.pathChecks[ask]
	if check == nil || check.answered || check.file.Path == "" || item.run.Allow(ask, true) != nil {
		return
	}
	check.answered = true
	p := &item.permissions
	if p.grants == nil {
		p.grants = make(map[harness.FilePermission]bool)
	}
	delete(p.denied, check.file.Path)
	p.grants[check.file] = true
	a.panelAnswered()
}

// The browser plugin serializes actions. Never carry a read grant through
// a handoff, a different origin, or an ambiguous set of pending actions.
func (item *taskItem) checkBrowserRead() {
	p := &item.permissions
	s := item.snap
	if s.State != harness.Asking || item.run == nil || item.sglive {
		return
	}
	if len(s.Asks) != 1 {
		p.browser = ""
		return
	}
	ask := s.Asks[0]
	if ask.Step.Tool != "voxt_browser" {
		return
	}
	if ask.BrowserOrigin == "" || ask.BrowserOrigin != p.browser {
		p.browser = ""
		return
	}
	if p.browserAnswered != ask.ID && item.run.Allow(ask.ID, true) == nil {
		p.browserAnswered = ask.ID
	}
}

func (a *app) allowTaskReads(id, ask string) {
	item := a.task(id)
	if item == nil || item.run == nil || item.sglive || item.snap.State != harness.Asking || len(item.snap.Asks) != 1 {
		return
	}
	pending := item.snap.Asks[0]
	if pending.ID != ask || pending.Step.Tool != "voxt_browser" || pending.BrowserOrigin == "" || item.permissions.browserAnswered == ask || item.run.Allow(ask, true) != nil {
		return
	}
	item.permissions.browser = pending.BrowserOrigin
	item.permissions.browserAnswered = ask
	a.panelAnswered()
}

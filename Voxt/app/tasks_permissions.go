package main

import (
	"path/filepath"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// One taskItem owns this state from the start of a turn until it rests.
// Keep refusals even if the file check was still in flight.
type taskPermissions struct {
	mode            string
	browser         string
	page            string
	browserAnswered string
	grants          map[documentGrant]bool
	denied          map[string]bool
}

// Explicitly distinguish a grant for a file from one for its immediate
// siblings. A directory named notes.txt must never match a file grant.
type documentGrant struct {
	file   harness.FilePermission
	folder bool
}

func grantFor(file harness.FilePermission, folder bool) documentGrant {
	if folder {
		file.Path = filepath.Dir(file.Path)
	}
	return documentGrant{file, folder}
}

func (p taskPermissions) allows(file harness.FilePermission, create bool) bool {
	if file.Path == "" || p.denied[file.Path] {
		return false
	}
	return p.grants[grantFor(file, false)] || p.grants[grantFor(file, true)] ||
		p.mode == settings.TaskAll || p.mode == settings.TaskCritical && create
}

func (p *taskPermissions) deny(step harness.Step) {
	if p.denied == nil {
		p.denied = make(map[string]bool)
	}
	p.denied[stepArgs(step).FilePath] = true
}

func (a *app) allowTaskFile(id, ask string, folder bool) {
	item := a.task(id)
	if item == nil || item.run == nil || item.sglive || item.snap.State != harness.Asking {
		return
	}
	check := item.pathChecks[ask]
	if check == nil || check.answered || check.file.Path == "" || folder && filepath.Dir(check.file.Path) == a.homeDir {
		return
	}
	if item.run.Allow(ask, true) != nil {
		return
	}
	check.answered = true
	p := &item.permissions
	if p.grants == nil {
		p.grants = make(map[documentGrant]bool)
	}
	delete(p.denied, check.file.Path)
	p.grants[grantFor(check.file, folder)] = true
	// Parallel calls may have finished checking their paths before this
	// decision. Recheck their targets before applying the new grant.
	for id, pending := range item.pathChecks {
		if !pending.answered && pending.ready && p.allows(pending.file, false) {
			delete(item.pathChecks, id)
		}
	}
	a.checkTaskPaths(item)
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
		p.browser, p.page = "", ""
		return
	}
	ask := s.Asks[0]
	if ask.Step.Tool != "voxt_browser" {
		return
	}
	if p.browserAnswered == ask.ID {
		return
	}
	if p.page != "" {
		if ask.BrowserOrigin == "" || stepArgs(ask.Step).URL != p.page {
			p.page = ""
			return
		}
		if item.run.Allow(ask.ID, true) == nil {
			p.browserAnswered = ask.ID
		}
		return
	}
	if ask.BrowserOrigin == "" || ask.BrowserOrigin != p.browser {
		p.browser, p.page = "", ""
		return
	}
	if item.run.Allow(ask.ID, true) == nil {
		p.browserAnswered = ask.ID
	}
}

func (a *app) allowTaskReads(id, ask string) {
	item := a.task(id)
	if item == nil || item.run == nil || item.sglive || item.snap.State != harness.Asking || len(item.snap.Asks) != 1 {
		return
	}
	pending := item.snap.Asks[0]
	if pending.ID != ask || pending.Step.Tool != "voxt_browser" || (pending.BrowserOrigin == "" && pending.BrowserPage == "") || item.permissions.browserAnswered == ask || item.run.Allow(ask, true) != nil {
		return
	}
	item.permissions.browser, item.permissions.page = pending.BrowserOrigin, pending.BrowserPage
	item.permissions.browserAnswered = ask
	a.panelAnswered()
}

// replyTask answers the request ask of task id, once. An error is a
// request gone, which its snapshot tells.
func (a *app) replyTask(id, ask string, allow bool) {
	if item := a.task(id); item != nil && item.run != nil && (!allow || item.needsTaskReply(ask)) && item.run.Allow(ask, allow) == nil {
		if !allow {
			item.permissions.browser, item.permissions.page = "", ""
		}
		if check := item.pathChecks[ask]; check != nil {
			check.answered = true
			if !allow {
				item.permissions.deny(check.step)
			}
		}
		a.panelAnswered()
	}
}

package main

import (
	"crypto/sha256"
	"net/url"
	"path/filepath"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type refusedAction struct {
	tool, consent, origin, page, act, signIn string
	mailRead, read, signedIn, again          bool
	input                                    [sha256.Size]byte
}

// Send reviews include a live draft outside Step.Input. Keep those separate.
// Match exact arguments without retaining another copy of typed text.
func controlAction(ask harness.Ask) (refusedAction, bool) {
	if ask.Mail != nil || ask.Step.Input == "" {
		return refusedAction{}, false
	}
	switch ask.Step.Tool {
	case "voxt_browser", "voxt_computer", "cua_run_code":
		return refusedAction{
			tool: ask.Step.Tool, consent: ask.ComputerConsent, origin: ask.BrowserOrigin, page: ask.BrowserPage,
			act: ask.BrowserAct, signIn: ask.SignIn, mailRead: ask.MailRead, read: ask.BrowserRead, signedIn: ask.SignedIn, again: ask.SignInAgain,
			input: sha256.Sum256([]byte(ask.Step.Input)),
		}, true
	}
	return refusedAction{}, false
}

// One taskItem owns this state from the start of a turn until it rests.
// Keep refusals even if the file check was still in flight.
type taskPermissions struct {
	mode         string
	mailCall     string
	browser      string
	page         string
	readAnswered string
	grants       map[documentGrant]bool
	refused      map[refusedAction]bool
	denied       map[string]bool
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

// Reuse only a single pending read within its approved scope.
func (item *taskItem) checkTaskRead() {
	item.reuseTaskRead()
	// The run reports the answer a moment later. Until then the card would
	// flash a question that is already settled.
	if s := &item.snap; s.State == harness.Asking && len(s.Asks) == 1 && item.permissions.readAnswered != "" && s.Asks[0].ID == item.permissions.readAnswered {
		s.State, s.Asks = harness.Working, nil
	}
}

func (item *taskItem) reuseTaskRead() {
	p := &item.permissions
	s := item.snap
	if s.State != harness.Asking || item.run == nil || item.sglive {
		return
	}
	if len(s.Asks) != 1 {
		p.browser, p.page, p.mailCall = "", "", ""
		return
	}
	ask := s.Asks[0]
	if p.readAnswered == ask.ID {
		return
	}
	if len(p.refused) != 0 {
		if key, ok := controlAction(ask); ok && p.refused[key] {
			if item.run.Allow(ask.ID, false) == nil {
				p.readAnswered = ask.ID
			}
			return
		}
	}
	if p.mailCall != "" {
		if ask.MailRead {
			if item.run.Allow(ask.ID, true) == nil {
				p.readAnswered, p.mailCall = ask.ID, ask.Step.ID
			}
			return
		}
		// The helper can ask for session consent after an approved read.
		// Always show that prompt, even for the same call.
		if ask.Step.Tool != "voxt_computer" || ask.Step.ID != p.mailCall || ask.ComputerConsent == "" || ask.ComputerConsent == "voxt-action" {
			p.mailCall = ""
		}
	}
	if ask.Step.Tool != "voxt_browser" {
		return
	}
	if p.page != "" {
		if ask.BrowserOrigin == "" || stepArgs(ask.Step).URL != p.page {
			p.page = ""
			return
		}
		if item.run.Allow(ask.ID, true) == nil {
			p.readAnswered = ask.ID
		}
		return
	}
	if p.browser == "" {
		return
	}
	args := stepArgs(ask.Step)
	switch {
	case ask.BrowserOrigin == p.browser || ask.BrowserAct == p.browser || ask.BrowserPage != "" && siteOf(ask.BrowserPage) == p.browser:
		if item.run.Allow(ask.ID, true) == nil {
			p.readAnswered = ask.ID
		}
	case ask.Matched && ask.Mail == nil && siteOf(args.URL) == p.browser && (args.Action == "open" || args.Action == "click" || args.Action == "fill"):
		// This one asks. Allowing it does not end the site's grant, refusing it does.
	default:
		p.browser = ""
	}
}

// siteOf is a page's origin as the plugin reports it for a read.
func siteOf(page string) string {
	u, err := url.Parse(page)
	if err != nil {
		return ""
	}
	return u.Scheme + "://" + strings.ToLower(u.Host)
}

func (a *app) allowTaskReads(id, ask string) { a.allowTaskPages(id, ask, false) }

// allowTaskSite covers opening and reading ordinary pages of one origin
// until the turn ends, the task leaves the site or the user refuses something.
func (a *app) allowTaskSite(id, ask string) { a.allowTaskPages(id, ask, true) }

func (a *app) allowTaskPages(id, ask string, site bool) {
	item := a.task(id)
	if item == nil || item.run == nil || item.sglive || item.snap.State != harness.Asking || len(item.snap.Asks) != 1 {
		return
	}
	pending := item.snap.Asks[0]
	browser := pending.Step.Tool == "voxt_browser" && (pending.BrowserOrigin != "" || pending.BrowserPage != "" || pending.BrowserAct != "")
	if pending.ID != ask || (!browser && !pending.MailRead) || (pending.BrowserAct != "" && !site) || item.permissions.readAnswered == ask || item.run.Allow(ask, true) != nil {
		return
	}
	switch {
	case pending.MailRead:
		item.permissions.mailCall = pending.Step.ID
	case site && pending.BrowserPage != "":
		item.permissions.browser, item.permissions.page = siteOf(pending.BrowserPage), ""
	case pending.BrowserAct != "":
		item.permissions.browser, item.permissions.page = pending.BrowserAct, ""
	default:
		item.permissions.browser, item.permissions.page = pending.BrowserOrigin, pending.BrowserPage
	}
	item.permissions.readAnswered = ask
	a.panelAnswered()
}

// replyTask answers the request ask of task id, once. An error is a
// request gone, which its snapshot tells.
func (a *app) replyTask(id, ask string, allow bool) {
	if item := a.task(id); item != nil && item.run != nil && (!allow || item.needsTaskReply(ask)) && item.run.Allow(ask, allow) == nil {
		if !allow {
			p := &item.permissions
			for _, pending := range item.snap.Asks {
				if pending.ID != ask {
					continue
				}
				if key, ok := controlAction(pending); ok {
					if p.refused == nil {
						p.refused = make(map[refusedAction]bool)
					}
					p.refused[key] = true
				}
				break
			}
			p.browser, p.page, p.mailCall = "", "", ""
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

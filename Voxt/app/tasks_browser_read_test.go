package main

import (
	"slices"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// listensOnCard records for item with the task shortcut, says whether its card shows it, and folds the card again.
func listensOnCard(t *testing.T, a *app, item *taskItem) bool {
	t.Helper()
	a.taskKeyPressed()
	if a.tasks.heardFor != item.id {
		t.Fatalf("the words are for %q, not %q", a.tasks.heardFor, item.id)
	}
	a.sess = session.Snapshot{ID: "voice", Task: true, State: session.Recording}
	a.panelListen()
	shown := a.taskVoiceOnCard()
	a.sess = session.Snapshot{}
	a.panelFold()
	return shown
}

func TestTaskBrowserReadGrant(t *testing.T) {
	const site = "https://mail.google.com"
	for _, mode := range []string{settings.TaskAutomatic, settings.TaskCritical, settings.TaskAll} {
		t.Run(mode, func(t *testing.T) {
			r := newPanelRig(t)
			r.a.setTaskPermission(mode)
			item := r.begin("check inbox")
			run := item.run.(*fakeTask)
			read := func(id, origin string, auto bool) {
				t.Helper()
				ask := harness.Ask{ID: id, Matched: true, BrowserOrigin: origin, Step: harness.Step{ID: id, Tool: "voxt_browser", Input: `{"action":"read","url":"` + origin + `/"}`}}
				r.change(item, func(s *harness.Snapshot) { s.State, s.Asks = harness.Asking, []harness.Ask{ask} })
				if slices.Contains(run.did, "allow "+id) != auto || item.needsTaskReply(id) == auto {
					t.Fatalf("%s: %v", id, run.did)
				}
			}
			read("once", site, false)
			click(t, r.tt, "Allow once")
			read("grant", site, false)
			r.a.allowTaskReads(item.id, "once")
			if item.permissions.browser != "" || slices.Contains(run.did, "allow grant") {
				t.Fatal("stale button granted a different read")
			}
			click(t, r.tt, "Allow this site for this turn")
			if !r.a.tasksSettingsModel().CanRevoke {
				t.Fatal("cannot revoke")
			}
			r.a.panelFold()
			read("again", site, true)
			if r.a.panel.open {
				t.Fatal("automatic read reopened panel")
			}
			if r.view().Capsule.Tone == toneNeed || r.a.tasksAsking() != 0 || r.a.panelTaskKey() {
				t.Fatal("an automatic read still requested attention or captured the shortcut")
			}
			if !listensOnCard(t, r.a, item) {
				t.Fatal("an automatic read kept the recording off the task card")
			}
			read("again2", site, true)
			r.change(item, func(s *harness.Snapshot) {
				s.Asks = []harness.Ask{{ID: "command", Step: harness.Step{Tool: "bash", Input: `{"command":"pwd"}`}}}
			})
			r.a.replyTask(item.id, "command", false)
			read("after-denial", site, false)
			if listensOnCard(t, r.a, item) {
				t.Fatal("a recording replaced a request that waits for the user")
			}
			r.a.allowTaskReads(item.id, "after-denial")
			read("other", "https://example.org", false)
			r.a.replyTask(item.id, "other", false)
			read("retry", site, false)
			r.a.allowTaskReads(item.id, "retry")
			r.a.revokeTaskPermissions()
			read("revoked", site, false)
			r.a.allowTaskReads(item.id, "revoked")
			for _, id := range []string{"login", "resume", "click", "fill", "send"} {
				ask := harness.Ask{ID: id, Step: harness.Step{Tool: "voxt_browser", Input: `{"action":"click","label":"Send"}`}}
				if id == "login" || id == "resume" {
					ask.SignIn = "mail.google.com"
					ask.SignedIn = id == "resume"
				}
				if id == "fill" {
					ask.Step.Input = `{"action":"fill"}`
				}
				if id == "send" {
					ask.Mail = &harness.MailReview{To: "qa@example.invalid", Body: "test"}
				}
				r.change(item, func(s *harness.Snapshot) { s.Asks = []harness.Ask{ask} })
				r.a.allowTaskReads(item.id, id)
				if slices.Contains(run.did, "allow "+id) || r.has("Allow this site for this turn") {
					t.Fatal(id, run.did)
				}
				read("after-"+id, site, false)
				r.a.allowTaskReads(item.id, "after-"+id)
			}
			r.change(item, func(s *harness.Snapshot) {
				s.Started = s.Started.Add(time.Second)
				s.State = harness.Working
				s.Asks = nil
			})
			read("follow-up", site, false)
			r.a.allowTaskReads(item.id, "follow-up")
			other := r.begin("separate task")
			r.a.panelShowTask(other.id)
			r.a.panelFold()
			read("background", site, true)
			if r.a.panel.current != other.id || r.a.taskListening() != other.id {
				t.Fatal("a background read redirected the folded task or voice input")
			}
			r.change(other, func(s *harness.Snapshot) {
				s.State = harness.Asking
				s.Asks = []harness.Ask{{ID: "another", Matched: true, BrowserOrigin: site, Step: harness.Step{Tool: "voxt_browser", Input: `{"action":"read","url":"https://mail.google.com/"}`}}}
			})
			if r.a.panel.current != other.id || !r.a.panel.open || r.a.panel.keyed || r.a.tasksAsking() != 1 {
				t.Fatal("the other task must still ask for permission without taking focus")
			}
			if slices.Contains(other.run.(*fakeTask).did, "allow another") || item.permissions.browser != site {
				t.Fatal("read grant not isolated by task")
			}
			r.a.stopTask(item.id)
			if item.permissions.browser != "" {
				t.Fatal("grant survived stop")
			}
		})
	}
}

func TestTaskExtensionOptIn(t *testing.T) {
	a, _, _ := newTasksApp(t)
	if a.tasksSettingsModel().Extension {
		t.Fatal("extension must be opt-in")
	}
	a.setTaskExtension(true)
	if !a.tasksSettingsModel().Extension {
		t.Fatal("extension setting not saved")
	}
	var cfg harness.Config
	configureTaskBrowser(&cfg, true, true, true)
	if cfg.BrowserLabels["extension"] != "true" || cfg.BrowserLabels["rememberMail"] != "" {
		t.Fatal("browser modes overlap")
	}
}

func TestTaskOpenAndReadPage(t *testing.T) {
	const origin = "https://example.org"
	const page = origin + "/report"
	for _, mode := range []string{"same", "other path", "unverified", "revoked", "open only", "next turn", "click"} {
		t.Run(mode, func(t *testing.T) {
			r := newPanelRig(t)
			item := r.begin("read the report")
			run := item.run.(*fakeTask)
			show := func(ask harness.Ask) {
				r.change(item, func(s *harness.Snapshot) { s.State, s.Asks = harness.Asking, []harness.Ask{ask} })
			}
			show(harness.Ask{ID: "open", Matched: true, BrowserPage: page, Step: harness.Step{Tool: "voxt_browser", Input: `{"action":"open","url":"` + page + `"}`}})
			if mode == "open only" {
				click(t, r.tt, "Open only")
			} else {
				click(t, r.tt, "Open and read")
			}
			if !slices.Contains(run.did, "allow open") {
				t.Fatal(run.did)
			}
			read := harness.Ask{ID: "read", Matched: true, BrowserOrigin: origin, Step: harness.Step{Tool: "voxt_browser", Input: `{"action":"read","url":"` + page + `"}`}}
			next := read
			switch mode {
			case "other path":
				next.Step.Input = `{"action":"read","url":"https://example.org/other"}`
			case "unverified":
				next.BrowserOrigin = ""
			case "click":
				next.BrowserOrigin = ""
				next.Step.Input = `{"action":"click","url":"` + page + `"}`
			case "revoked":
				r.a.revokeTaskPermissions()
			case "next turn":
				r.change(item, func(s *harness.Snapshot) {
					s.Started = s.Started.Add(time.Second)
					s.State = harness.Working
					s.Asks = nil
				})
			}
			r.a.panelFold()
			show(next)
			if slices.Contains(run.did, "allow read") != (mode == "same") || mode == "same" && r.a.panel.open {
				t.Fatal(mode, run.did)
			}
			read.ID = "again"
			show(read)
			if slices.Contains(run.did, "allow again") != (mode == "same") {
				t.Fatal("only verified reads of the same page should continue", run.did)
			}
			r.a.revokeTaskPermissions()
			read.ID = "end"
			show(read)
			if slices.Contains(run.did, "allow end") {
				t.Fatal("read after revocation")
			}
		})
	}
}

// One choice covers the pages of a site, also when the task opens the next one
// or the user allows a click there. Leaving the site or a refusal ends it.
func TestTaskSiteGrant(t *testing.T) {
	const site = "https://example.org"
	r := newPanelRig(t)
	item := r.begin("count the reports")
	run := item.run.(*fakeTask)
	step := func(id, action, page string) harness.Ask {
		ask := harness.Ask{ID: id, Matched: true, Step: harness.Step{ID: id, Tool: "voxt_browser", Input: `{"action":"` + action + `","url":"` + page + `"}`}}
		switch action {
		case "open":
			ask.BrowserPage = page
		case "read":
			ask.BrowserOrigin = siteOf(page)
		}
		return ask
	}
	show := func(ask harness.Ask, auto bool) {
		t.Helper()
		r.change(item, func(s *harness.Snapshot) { s.State, s.Asks = harness.Asking, []harness.Ask{ask} })
		if slices.Contains(run.did, "allow "+ask.ID) != auto || item.needsTaskReply(ask.ID) == auto {
			t.Fatalf("%s: %v", ask.ID, run.did)
		}
		if asks := item.snap.State == harness.Asking; asks == auto {
			t.Fatalf("%s: the card asks: %v", ask.ID, asks)
		}
	}
	grant := func(id string) {
		t.Helper()
		show(step(id, "open", site+"/page/1"), false)
		click(t, r.tt, "Allow this site for this turn")
	}
	grant("first")
	if !r.a.tasksSettingsModel().CanRevoke {
		t.Fatal("cannot revoke")
	}
	show(step("read 1", "read", site+"/page/1"), true)
	show(step("open 2", "open", site+"/page/2"), true)
	show(step("read 2", "read", site+"/page/2"), true)
	show(step("click", "click", site+"/page/2"), false)
	r.a.replyTask(item.id, "click", true)
	show(step("read 3", "read", site+"/page/2"), true)
	show(step("fill", "fill", site+"/page/2"), false)
	r.a.replyTask(item.id, "fill", false)
	show(step("refused", "read", site+"/page/2"), false)

	grant("before query")
	query := step("query", "open", site+"/list?p=2")
	query.BrowserPage = "" // the harness offers no reuse for it
	show(query, false)
	r.a.replyTask(item.id, "query", true)
	show(step("read query", "read", site+"/list?p=2"), true)
	r.a.revokeTaskPermissions()

	// An open asks for its page in the same step, and the card says so.
	again := step("same step", "open", site+"/page/1")
	again.BrowserPage, again.BrowserOrigin, again.BrowserRead = "", site, true
	show(again, false)
	if !r.has("Share this page’s text and controls with your task model?") {
		t.Fatal(r.tt.Texts())
	}
	click(t, r.tt, "Allow this site for this turn")
	show(step("read again", "read", site+"/page/1"), true)
	r.a.revokeTaskPermissions()

	send := step("send", "click", site+"/")
	send.Mail = &harness.MailReview{To: "qa@example.invalid", Body: "test"}
	for _, ask := range []harness.Ask{
		step("other site", "open", "https://example.com/"), step("subdomain", "open", "https://a.example.org/"),
		step("suffix", "open", site+".example.com/"), step("click elsewhere", "click", "https://example.com/"), send,
	} {
		grant("before " + ask.ID)
		show(ask, false)
		r.a.replyTask(item.id, ask.ID, true)
		show(step("after "+ask.ID, "read", site+"/page/1"), false)
	}
	// An address with a port asks, but the default one is the same site and keeps the choice.
	grant("before port")
	port := step("port", "open", "https://EXAMPLE.org:443/page/2")
	port.BrowserPage = "" // the harness offers no reuse for it
	show(port, false)
	r.a.replyTask(item.id, "port", true)
	show(step("after port", "open", site+"/page/2"), true)
	act := step("act", "click", site+"/page/2")
	act.BrowserAct = site
	show(act, true)
	show(step("other port", "open", site+":8443/"), false)
	r.a.replyTask(item.id, "other port", true)

	// It ends with the turn, for pages and for clicks.
	for _, next := range []harness.Ask{step("next open", "open", site+"/page/2"), {ID: "next act", Matched: true, BrowserAct: site, Step: act.Step}} {
		grant("before " + next.ID)
		r.change(item, func(s *harness.Snapshot) {
			s.Started, s.State, s.Asks = s.Started.Add(time.Second), harness.Working, nil
		})
		show(next, false)
		r.a.replyTask(item.id, next.ID, true)
	}
	grant("before revoke")
	r.a.revokeTaskPermissions()
	show(step("revoked", "open", site+"/page/2"), false)
}

func TestTaskMailReadGrant(t *testing.T) {
	r := newPanelRig(t)
	item := r.begin("read Apple Mail")
	run := item.run.(*fakeTask)
	read := harness.Ask{Matched: true, MailRead: true, ComputerConsent: "voxt-action", Step: harness.Step{Tool: "voxt_computer", Input: `{"app":"com.apple.mail","action":"read"}`}}
	request := func(id string, ask harness.Ask, auto bool) {
		t.Helper()
		ask.ID = id
		if ask.Step.ID == "" {
			ask.Step.ID = id
		}
		r.change(item, func(s *harness.Snapshot) { s.State, s.Asks = harness.Asking, []harness.Ask{ask} })
		if slices.Contains(run.did, "allow "+id) != auto || item.needsTaskReply(id) == auto {
			t.Fatalf("%s: %v", id, run.did)
		}
	}
	request("once", read, false)
	click(t, r.tt, "Allow this action")
	request("grant", read, false)
	r.a.allowTaskReads(item.id, "once")
	if item.permissions.mailCall != "" {
		t.Fatal("stale decision granted reads")
	}
	click(t, r.tt, "Allow reads for this turn")
	consent := read
	consent.MailRead = false
	consent.Step.ID = "grant"
	consent.ComputerConsent = "Allow computer use to launch if needed, read, capture, and control Mail?"
	request("session", consent, false)
	click(t, r.tt, "Allow for session")
	request("second", read, true)
	request("third", read, true)
	r.a.revokeTaskPermissions()
	request("revoked", read, false)
	r.a.allowTaskReads(item.id, "revoked")
	consent.Step.ID = "revoked"
	request("deny-session", consent, false)
	r.a.replyTask(item.id, "deny-session", false)
	r.change(item, func(s *harness.Snapshot) {
		consent.ID = "session-retry"
		s.Asks = []harness.Ask{consent}
	})
	if !slices.Contains(run.did, "refuse session-retry") || item.needsTaskReply("session-retry") {
		t.Fatal(run.did)
	}
	request("after-denial", read, false)
	r.a.allowTaskReads(item.id, "after-denial")
	r.change(item, func(s *harness.Snapshot) {
		s.Asks = []harness.Ask{read, read}
	})
	if item.permissions.mailCall != "" {
		t.Fatal("grant survived parallel requests")
	}
	request("single", read, false)
	for _, step := range []harness.Step{
		{Tool: "voxt_computer", Input: `{"app":"com.apple.mail","action":"invoke","element":"e1"}`},
		{Tool: "voxt_computer", Input: `{"app":"com.apple.mail","action":"fill","element":"e1","value":"hello"}`},
		{Tool: "voxt_computer", Input: `{"app":"com.apple.Safari","action":"read"}`},
		{Tool: "bash", Input: `{"command":"osascript -e 'return 1'"}`},
	} {
		id := step.Input
		r.a.allowTaskReads(item.id, item.snap.Asks[0].ID)
		if item.permissions.mailCall == "" {
			t.Fatal("missing grant")
		}
		request(id, harness.Ask{Step: step, ComputerConsent: "voxt-action"}, false)
		if item.permissions.mailCall != "" {
			t.Fatal("grant survived a different action")
		}
		r.a.replyTask(item.id, id, false)
		request("after-"+id, read, false)
	}
	r.a.allowTaskReads(item.id, item.snap.Asks[0].ID)
	r.a.stopTask(item.id)
	if item.permissions.mailCall != "" {
		t.Fatal("grant survived stop")
	}
}

func TestTaskControlRefusalLastsOneTurn(t *testing.T) {
	r := newPanelRig(t)
	item := r.begin("read a page")
	run := item.run.(*fakeTask)
	request := func(id, url string) {
		r.change(item, func(s *harness.Snapshot) {
			s.State = harness.Asking
			s.Asks = []harness.Ask{{ID: id, Step: harness.Step{ID: id, Tool: "voxt_browser", Input: `{"action":"read","url":"` + url + `"}`}}}
		})
	}
	const page = "https://mail.google.com/mail/u/0/"
	request("first", page)
	r.a.replyTask(item.id, "first", false)
	r.a.panelFold()
	request("retry", page)
	if r.a.panel.open || !slices.Contains(run.did, "refuse retry") || item.needsTaskReply("retry") {
		t.Fatalf("repeated prompt: open=%t, calls=%v", r.a.panel.open, run.did)
	}
	r.change(item, func(s *harness.Snapshot) {
		other := s.Asks[0]
		other.ID, other.SignIn = "login", "mail.google.com"
		s.Asks = []harness.Ask{other}
	})
	if !r.a.panel.open || !item.needsTaskReply("login") {
		t.Fatal("login consent must remain separate")
	}
	request("other", "https://example.org/two")
	if !item.needsTaskReply("other") {
		t.Fatal("new destination must ask")
	}
	r.change(item, func(s *harness.Snapshot) {
		s.State = harness.Working
		s.Asks = nil
		s.Started = s.Started.Add(time.Second)
	})
	request("new", page)
	if !item.needsTaskReply("new") {
		t.Fatal("refusal crossed turns")
	}
}

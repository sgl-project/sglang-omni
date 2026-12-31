package main

import (
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/trust"
)

func (f *fakeTask) Holds() bool { return f.holds }
func (f *fakeTask) Revoke()     { f.do("revoke") }
func (f *fakeTask) AllowMore(ask string) error {
	f.do("allow more " + ask)
	return nil
}

// siteAsk is a step at a site, as the harness offers it.
func siteAsk(id, op string, offer bool) harness.Ask {
	return harness.Ask{
		ID: id, Matched: true, Op: op, Origin: "https://example.org", Verdict: trust.Verdict{Offer: offer},
		Step: harness.Step{ID: id, Tool: "voxt_browser", Input: `{"action":"` + op + `","url":"https://example.org/list","label":"Next","description":"Send the form"}`},
	}
}

// The card offers what the harness says, and passes the choice on.
func TestTaskSiteChoice(t *testing.T) {
	r := newPanelRig(t)
	item := r.begin("count the reports")
	run := item.run.(*fakeTask)
	show := func(ask harness.Ask) {
		t.Helper()
		r.change(item, func(s *harness.Snapshot) { s.State, s.Asks = harness.Asking, []harness.Ask{ask} })
		if !item.needsTaskReply(ask.ID) || !r.view().Open {
			t.Fatalf("%s does not ask", ask.ID)
		}
	}
	const once, turn = "Allow once", "Allow this site for this task"
	show(siteAsk("1", "click", false))
	if r.has(turn) || !r.has("Allow this action") || !r.has("This could send or submit information immediately. Check the target in the app before allowing.") {
		t.Fatal(r.tt.Texts())
	}
	show(siteAsk("2", "click", true))
	click(t, r.tt, turn)
	show(siteAsk("3", "click", true))
	click(t, r.tt, once)
	// An open asks for its page in the same step, and the card says so.
	read := siteAsk("4", "open", false)
	read.Op = "read"
	show(read)
	if !r.has("Share this page’s text and controls with your task model?") {
		t.Fatal(r.tt.Texts())
	}
	r.a.replyTask(item.id, "4", false)
	if want := []string{"start", "allow more 2", "allow 3", "refuse 4"}; !slices.Equal(run.did, want) {
		t.Fatalf("%q, want %q", run.did, want)
	}
	// A wider choice must not hide what an unclear click can do.
	for _, clear := range []bool{false, true} {
		ask := siteAsk("5", "click", true)
		ask.Facts.Clear = clear
		v := buildTaskAsk(i18n.CurrentTranslator(), ask, taskStateInput{})
		if (v.Warning == "") != clear || !strings.Contains(v.Impact, "Send the form") || !strings.Contains(v.Impact, "If you allow this site") {
			t.Fatalf("%+v", v)
		}
	}
	// Typing that a page can save says so, and can be allowed for the page.
	for _, page := range []bool{false, true} {
		ask := siteAsk("5", "fill", true)
		ask.Verdict.Page, ask.Facts.Page = page, trust.Place{Key: "https://example.org/note"}
		v := buildTaskAsk(i18n.CurrentTranslator(), ask, taskStateInput{})
		if !strings.Contains(v.Impact, "This page can save text as it is typed.") || strings.Contains(v.Impact, "If you allow this site") == page || (v.OfferMore == "Allow typing on this page for this task") != page {
			t.Fatalf("%+v", v)
		}
	}
	// The read that follows an allowed open has no card of its own.
	for _, offer := range []bool{false, true} {
		if v := buildTaskAsk(i18n.CurrentTranslator(), siteAsk("6", "open", offer), taskStateInput{}); !strings.Contains(v.Impact, "Your task model gets the page’s text and controls.") {
			t.Fatalf("an open that also shares the page: %+v", v)
		}
	}
}

// One button takes back what the user allowed in every running task.
func TestTaskSitesCanBeRevoked(t *testing.T) {
	r := newPanelRig(t)
	item := r.begin("count the reports")
	run := item.run.(*fakeTask)
	if r.a.tasksSettingsModel().CanRevoke {
		t.Fatal("nothing to revoke")
	}
	if run.holds = true; !r.a.tasksSettingsModel().CanRevoke {
		t.Fatal("cannot revoke")
	}
	// A site stays allowed while the task rests.
	if answer(r.a, item, "done"); !r.a.tasksSettingsModel().CanRevoke {
		t.Fatal("cannot revoke at rest")
	}
	if r.a.revokeTaskPermissions(); !slices.Contains(run.did, "revoke") {
		t.Fatal(run.did)
	}
}

func TestTaskAccountOptIn(t *testing.T) {
	a, _, _ := newTasksApp(t)
	if a.tasksSettingsModel().Chrome {
		t.Fatal("the user's own Chrome must be opt-in")
	}
	a.setTaskRememberMail(true)
	a.setTaskAccount(true)
	var cfg harness.Config
	configureTaskBrowser(&cfg, true, a.prefs.Features.TaskRememberMail, a.prefs.Features.TaskAccount)
	if !ownChromeHere {
		// Windows: a choice of the user's Chrome saved on a Mac reaches no task.
		if a.tasksSettingsModel().Chrome || !a.tasksSettingsModel().NoOwnChrome || cfg.Account != "" || cfg.BrowserLabels["rememberMail"] != "true" {
			t.Fatalf("the user's Chrome on Windows: %+v", cfg)
		}
		return
	}
	if !a.tasksSettingsModel().Chrome || !a.tasksSettingsModel().RememberMail || cfg.Account != "chrome" || cfg.BrowserLabels["rememberMail"] != "true" {
		t.Fatalf("the choice does not reach the task: %+v", cfg)
	}
	a.setTaskAccount(false)
	if a.tasksSettingsModel().Chrome || a.prefs.Features.TaskAccount != "" {
		t.Fatal("not taken back")
	}
}

func TestTaskMailReadScope(t *testing.T) {
	r := newPanelRig(t)
	item := r.begin("read Apple Mail")
	run := item.run.(*fakeTask)
	ask := harness.Ask{Matched: true, MailRead: true, ComputerConsent: "voxt-action", Verdict: trust.Verdict{Offer: true},
		Step: harness.Step{Tool: "voxt_computer", Input: `{"app":"com.apple.mail","action":"read"}`}}
	show := func(id string) {
		ask.ID = id
		r.change(item, func(s *harness.Snapshot) { s.State, s.Asks = harness.Asking, []harness.Ask{ask} })
	}
	show("1")
	click(t, r.tt, "Allow this action")
	show("2")
	click(t, r.tt, "Allow reads for this turn")
	ask.Verdict.Offer = false
	show("3")
	if r.has("Allow reads for this turn") || !slices.Equal(run.did, []string{"start", "allow 1", "allow more 2"}) {
		t.Fatal(run.did)
	}
}

// An answer that does not get through brings its question back, with the words.
func TestTaskAnswerStaysUntilTheTurnEnds(t *testing.T) {
	r := newPanelRig(t)
	item := r.begin("book a trip")
	ask := harness.Ask{ID: "1", Questions: []harness.Question{{ID: "city", Text: "Where?"}}}
	show := func(state harness.State, asks ...harness.Ask) {
		r.change(item, func(s *harness.Snapshot) { s.State, s.Asks = state, asks })
	}
	show(harness.Asking, ask)
	typed := "Paris"
	r.a.tasksUI.typed = map[string]*string{item.id + "/1/city": &typed}
	r.a.sendTaskAnswers(item.id, "1")
	show(harness.Working)
	show(harness.Asking, ask)
	if got := r.a.taskAnswers(item.id, "1", ask.Questions); got["city"] != "Paris" {
		t.Fatal("the words are gone", got)
	}
	show(harness.Waiting)
	if len(r.a.tasksUI.typed) != 0 {
		t.Fatal("kept after the turn")
	}
}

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

// Steps that need no answer never reach the app, so only a request that waits
// keeps a recording off the card.
func TestTaskRecordingOnCard(t *testing.T) {
	r := newPanelRig(t)
	item := r.begin("count the reports")
	if !listensOnCard(t, r.a, item) {
		t.Fatal("the recording of a working task is not on its card")
	}
	r.change(item, func(s *harness.Snapshot) {
		s.State, s.Asks = harness.Asking, []harness.Ask{siteAsk("open", "open", true)}
	})
	if listensOnCard(t, r.a, item) {
		t.Fatal("a recording replaced a request that waits for the user")
	}
}

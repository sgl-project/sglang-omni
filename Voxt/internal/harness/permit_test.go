package harness

import (
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/trust"
)

const (
	siteA = "https://a.example.org"
	siteB = "https://b.example.org"
)

func atWork(t *testing.T) *factsSession {
	return newFactsSession(t, Config{Computer: true, ID: "main"})
}

func TestTwoSitesStayGranted(t *testing.T) {
	f := atWork(t)
	for i, site := range []string{siteA, siteB} {
		if !f.open([]string{"one", "two"}[i], site, true) {
			t.Fatal("a new site did not ask")
		}
		f.answer(true, true)
	}
	for i, site := range []string{siteA, siteB, siteA} {
		if f.open([]string{"three", "four", "five"}[i], site, true) {
			t.Fatalf("%s asked again", site)
		}
	}
	// An address that the model wrote still asks.
	if !f.open("six", siteA, false) || f.s.snap.Asks[0].Verdict.Offer {
		t.Fatalf("%+v", f.s.snap.Asks)
	}
}

func TestSiteGrantHoldsForTheTask(t *testing.T) {
	f := atWork(t)
	f.open("one", siteA, true)
	if !f.s.snap.Asks[0].Verdict.Offer {
		t.Fatal("not offered")
	}
	f.answer(true, true)
	if f.open("two", siteA, true) {
		t.Fatal("asked in the same turn")
	}
	f.s.trust.Begin("")
	if f.open("three", siteA, true) {
		t.Fatal("a follow-up asked again")
	}
	f.s.rest(Stopped, "", nil)
	if !f.s.Holds() {
		t.Fatal("the end of a turn took it back")
	}
	if f.s.Revoke(); f.s.Holds() {
		t.Fatal("cannot be revoked")
	}
}

func TestMailReadsHoldForTheTurn(t *testing.T) {
	f := atWork(t)
	ask := func(call, input, reason string) bool {
		f.ask("main", call, "voxt_computer", input, reason)
		return len(f.s.Snapshot().Asks) == 1
	}
	const read = `{"app":"com.apple.mail","action":"read"}`
	if !ask("one", read, "voxt-mail-read") {
		t.Fatal("read mail without a question")
	}
	f.answer(true, true)
	if ask("two", read, "voxt-mail-read") {
		t.Fatal("asked again in the same turn")
	}
	for i, step := range [][2]string{
		{`{"app":"com.apple.mail","action":"invoke","element":"e1"}`, "voxt-action"},
		{`{"app":"com.apple.Notes","action":"read"}`, "voxt-action"},
		{read, "voxt-session:Allow computer use to launch if needed, read, capture, and control Mail?"},
	} {
		if !ask(string(rune('a'+i)), step[0], step[1]) || f.s.Snapshot().Asks[0].Verdict.Offer {
			t.Fatalf("%s: %+v", step, f.s.Snapshot().Asks)
		}
		f.answer(true, true)
	}
	// The plugin reads these names as they are written. Another spelling must
	// not make a step look like the granted one.
	for i, input := range []string{
		`{"app":"com.apple.mail","action":"invoke","element":"7","Action":"read"}`,
		`{"app":"com.apple.Notes","action":"read","App":"com.apple.mail"}`,
		`{"app":"com.apple.mail","action":"invoke","action":"read"}`,
	} {
		for j, reason := range []string{"voxt-action", "voxt-mail-read"} {
			f.ask("main", string(rune('p'+2*i+j)), "voxt_computer", input, reason)
			if !strings.Contains(f.out.String(), "rejected") {
				t.Fatalf("%s as %s: %s", input, reason, f.out.String())
			}
		}
	}
	if f.s.trust.Begin(""); !ask("three", read, "voxt-mail-read") {
		t.Fatal("a mail grant outlived the turn")
	}
}

func TestRefusalIsAboutOneStep(t *testing.T) {
	f := atWork(t)
	const page = `{"action":"%","url":"https://a.example.org/x","element":"3","label":"Next"}`
	read := func(call string) {
		f.ask("main", call, "voxt_browser", `{"action":"read","url":"https://a.example.org/x"}`, strings.Replace(openFacts(siteA, true), `"open"`, `"read"`, 1))
	}
	read("one")
	f.answer(true, true)
	element := "3"
	click := func(call, label string) {
		reason := strings.NewReplacer(`"Next"`, `"`+label+`"`, `"3"`, `"`+element+`"`).Replace(clickFacts(siteA, "", `,"acts":true`))
		f.ask("main", call, "voxt_browser", strings.NewReplacer("%", "click", "Next", label, `"3"`, `"`+element+`"`).Replace(page), reason)
	}
	click("two", "Buy")
	f.out.Reset()
	f.answer(false, false)
	if got := f.said("why"); !strings.Contains(f.out.String(), "rejected") || len(got) != 1 || got[0] != whyDeclined {
		t.Fatalf("%s, told %q", f.out.String(), got)
	}
	click("three", "Buy")
	if len(f.s.snap.Asks) != 0 || !strings.Contains(f.out.String(), "rejected") {
		t.Fatal("the same step asked again")
	}
	// Also if the task names the control in another way.
	for i, named := range []string{`"element":"3"`, `"label":"buy"`} {
		f.ask("main", string(rune('x'+i)), "voxt_browser", `{"action":"click","url":"https://a.example.org/x",`+named+`}`, strings.Replace(clickFacts(siteA, "", `,"acts":true`), "Next", "Buy", 1))
		if len(f.s.snap.Asks) != 0 || !strings.Contains(f.out.String(), "rejected") {
			t.Fatalf("asked again for %s", named)
		}
	}
	read("four")
	if len(f.s.snap.Asks) != 0 || !strings.Contains(f.out.String(), "allowed-once") {
		t.Fatal("reading stopped with the refused click")
	}
	// Errors after a refusal are not refusals.
	f.result("two", whyDeclined)
	for _, label := range []string{"Next", "Newest"} {
		f.ask("main", label, "voxt_browser", strings.NewReplacer("%", "click", "Next", label).Replace(page), strings.Replace(clickFacts(siteA, "", ""), "Next", label, 1))
		f.result(label, "Page changed during approval. Read the page again.")
	}
	if now := f.s.Snapshot(); now.State != Working || now.Reason != "" {
		t.Fatalf("a stale page stopped the task: %s %s", now.State, now.Reason)
	}
	// Another control with the same name is another step.
	element = "4"
	if click("twin", "Buy"); len(f.s.Snapshot().Asks) != 1 {
		t.Fatal("refused a control the user never saw")
	}
	f.answer(true, false)
	element = "3"
	f.s.trust.More("buy it after all")
	if click("five", "Buy"); len(f.s.snap.Asks) != 1 {
		t.Fatal("the user cannot ask for it again")
	}
	f.answer(false, false)
	// The same with an option of a question.
	f.s.ask(Ask{Questions: []Question{{ID: "q", Text: "Buy it after all?", Options: []Option{{Label: "Yes"}}}}}, asked{p: f.s.p, rpc: []byte("99")})
	if err := f.s.Answer(f.s.Snapshot().Asks[0].ID, map[string]string{"q": "Yes"}); err != nil {
		t.Fatal(err)
	}
	f.wait()
	if click("six", "Buy"); len(f.s.Snapshot().Asks) != 1 {
		t.Fatal("the chosen option did not count")
	}
	f.answer(false, false)
	// The third different step ends the turn, also while another request is open.
	click("seven", "Pay")
	f.answer(false, false)
	if now := f.s.Snapshot(); now.State != Working {
		t.Fatalf("stopped after two: %s", now.State)
	}
	click("eight", "Order")
	click("nine", "Rent")
	f.s.snap.Words, f.s.passed = []string{"go"}, 1
	order := f.s.Snapshot().Asks[0].ID
	if err := f.s.Allow(order, false); err != nil {
		t.Fatal(err)
	}
	f.s.wait(func() {})
	if now := f.s.Snapshot(); now.State.Busy() && now.State != Stopping || now.Reason != ReasonRefused {
		t.Fatalf("after three: %s %s", now.State, now.Reason)
	}
}

// A card that offers a site asks about the site. One no covers its other steps
// and the other cards that wait, until the user says more.
func TestRefusedSiteAsksOnce(t *testing.T) {
	f := atWork(t)
	click := func(call, label string) {
		f.ask("main", call, "voxt_browser", `{"action":"click","url":"https://a.example.org/x","element":"3","label":"`+label+`"}`, strings.Replace(clickFacts(siteA, "", ""), "Next", label, 1))
	}
	click("one", "Medium")
	click("two", "Cheese")
	if len(f.s.Snapshot().Asks) != 2 {
		t.Fatalf("%+v", f.s.Snapshot().Asks)
	}
	f.answer(false, false)
	if now := f.s.Snapshot(); len(now.Asks) != 0 || now.State != Working {
		t.Fatalf("%s, still asks %+v", now.State, now.Asks)
	}
	if click("three", "Large"); len(f.s.Snapshot().Asks) != 0 || !strings.Contains(f.out.String(), "rejected") {
		t.Fatal("asked again for the refused site")
	}
	for _, why := range f.said("why") {
		if why != whyAway {
			t.Errorf("told the model %q", why)
		}
	}
	f.s.trust.More("go on with that site")
	if click("four", "Small"); len(f.s.Snapshot().Asks) != 1 {
		t.Fatal("the user cannot ask for it again")
	}
}

// The card of an open says that the model gets the page, so its read needs no
// second one, for that call and site alone.
func TestAllowedOpenCoversItsRead(t *testing.T) {
	const local = "http://localhost:3000"
	f := atWork(t)
	read := func(origin string) string { return strings.Replace(openFacts(origin, true), `"open"`, `"read"`, 1) }
	if !f.open("one", local, true) {
		t.Fatal("a local page did not ask")
	}
	f.answer(true, false)
	f.out.Reset()
	if f.again("main", "one", "voxt_browser", read(local)); len(f.s.Snapshot().Asks) != 0 || !strings.Contains(f.out.String(), "allowed-once") {
		t.Fatalf("asked twice for one open: %s", f.out.String())
	}
	f.result("one", "read")
	f.ask("main", "two", "voxt_browser", `{"action":"read","url":"`+local+`/one"}`, read(local))
	if len(f.s.Snapshot().Asks) != 1 {
		t.Fatal("a later read did not ask")
	}
}

// The jobs can be busy when the user allows a site and then thinks better of it.
func TestRevokeWinsOverAQueuedAnswer(t *testing.T) {
	f := atWork(t)
	f.open("one", siteA, true)
	gate := make(chan struct{})
	f.s.do(func() { <-gate })
	if err := f.s.AllowMore(f.s.Snapshot().Asks[0].ID); err != nil {
		t.Fatal(err)
	}
	f.s.Revoke()
	close(gate)
	f.wait()
	if f.s.Holds() || !strings.Contains(f.out.String(), "allowed-once") {
		t.Fatalf("the grant came back, or the step did not run: %s", f.out.String())
	}
}

// Two steps can wait at once. The answer to one can answer the other.
func TestGrantAnswersOpenAsks(t *testing.T) {
	f := atWork(t)
	f.open("one", siteA, true)
	f.open("two", siteA, true)
	f.open("three", siteB, true)
	f.answer(true, true)
	if asks := f.s.Snapshot().Asks; len(asks) != 1 || asks[0].Origin != siteB || strings.Count(f.out.String(), "allowed-once") != 2 {
		t.Fatalf("%+v %s", asks, f.out.String())
	}
	f.s.Revoke()
	f.wait()
	if len(f.s.Snapshot().Asks) != 1 || !f.open("four", siteA, true) {
		t.Fatal("a revoked site stayed granted")
	}
}

// The plugin has to know what the user says before the model does.
func TestWordsReachThePluginFirst(t *testing.T) {
	f := atWork(t)
	f.s.tell(request{words: "看看 " + siteA + "/list", selection: "a selected text"})
	f.mu.Lock()
	defer f.mu.Unlock()
	if len(f.heard) < 2 || f.heard[0]["method"] != "more" || f.heard[0]["words"] != "看看 "+siteA+"/list" || f.heard[0]["selection"] != "a selected text" {
		t.Fatalf("%v", f.heard)
	}
	for _, m := range f.heard[1:] {
		if m["method"] == "steer" && strings.Contains(m["text"].(string), "a selected text") {
			return
		}
	}
	t.Fatalf("never steered: %v", f.heard)
}

// The task repeats a control step that the user refused. It reaches nobody,
// so a folded panel stays folded (#6595). Another step, signing in at the same
// site and the next turn ask.
func TestTaskControlRefusalLastsOneTurn(t *testing.T) {
	const page, app = `{"action":"read","url":"https://a.example.org/x"}`, `{"app":"com.apple.Notes","action":"read"}`
	read := func(origin string) string { return strings.Replace(openFacts(origin, true), `"open"`, `"read"`, 1) }
	for _, tc := range []struct{ tool, input, reason string }{
		{"voxt_browser", page, read(siteA)},
		{"voxt_computer", app, "voxt-action"},
		{"cua_run_code", `{"code":"click(3)"}`, "run"},
	} {
		f := atWork(t)
		asks := func(call, tool, input, reason string) bool {
			f.ask("main", call, tool, input, reason)
			return len(f.s.Snapshot().Asks) == 1
		}
		if !asks("first", tc.tool, tc.input, tc.reason) {
			t.Fatalf("%s did not ask", tc.tool)
		}
		f.answer(false, false)
		if asks("retry", tc.tool, tc.input, tc.reason) || !strings.Contains(f.out.String(), "rejected") {
			t.Fatalf("%s asked again: %s", tc.tool, f.out.String())
		}
		if !asks("login", "voxt_browser", `{"action":"sign_in","url":"https://a.example.org/"}`, signInFacts(siteA, "once:1", "ask")) {
			t.Fatal("login consent must remain separate")
		}
		f.answer(true, false)
		if !asks("other", "voxt_browser", strings.Replace(page, "a.example", "b.example", 1), read(siteB)) {
			t.Fatal("new destination must ask")
		}
		f.answer(true, false)
		if f.s.trust.Begin(""); !asks("new", tc.tool, tc.input, tc.reason) {
			t.Fatalf("%s: refusal crossed turns", tc.tool)
		}
	}
}

const signedIn = "once:0b7c9a52"

func TestStepTellsWhoseSignInItUses(t *testing.T) {
	f := atWork(t)
	f.ask("main", "a", "voxt_browser", `{"action":"open","url":"https://a.example.org/x"}`, withAccount(openFacts(siteA, true), signedIn))
	f.answer(false, false)
	if step := f.s.Snapshot().Steps[0]; step.Account != "a.example.org" || !step.Denied {
		t.Fatalf("%+v", step)
	}
}

// Where the user signed in they allow the site for the task. What sends, and what
// Voxt does not recognise, still asks.
func TestSignedInSiteStillAsksBeforeSending(t *testing.T) {
	f := atWork(t)
	const open = `{"action":"open","url":"https://a.example.org/x"}`
	f.ask("main", "1", "voxt_browser", open, withAccount(openFacts(siteA, true), signedIn))
	f.answer(true, true)
	click := func(call, control string) []Ask {
		f.ask("main", call, "voxt_browser", `{"action":"click","url":"https://a.example.org/x","element":"3"}`, clickFacts(siteA, signedIn, control))
		return f.s.Snapshot().Asks
	}
	if asks := click("2", `,"sure":true`); len(asks) != 0 {
		t.Fatalf("%+v", asks)
	}
	for call, control := range map[string]string{"3": `,"sure":true,"acts":true`, "4": `,"sure":true,"submits":true`, "5": ""} {
		if asks := click(call, control); len(asks) != 1 || asks[0].Verdict.Offer {
			t.Fatalf("%s: %+v", control, asks)
		}
		f.answer(true, false)
	}
	f.s.trust.Begin("")
	if f.ask("main", "6", "voxt_browser", open, withAccount(openFacts(siteA, true), signedIn)); len(f.s.Snapshot().Asks) != 0 {
		t.Fatal("a follow-up asked again for the signed-in site")
	}
	f.s.trust = trust.New()
	if f.ask("main", "7", "voxt_browser", open, withAccount(openFacts(siteA, true), signedIn)); len(f.s.Snapshot().Asks) != 1 {
		t.Fatal("the choice for the signed-in site outlived the task")
	}
}

func withAccount(facts, account string) string {
	return strings.Replace(facts, `"account":""`, `"account":"`+account+`"`, 1)
}

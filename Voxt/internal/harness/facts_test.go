package harness

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/trust"
)

func openFacts(origin string, known bool) string {
	return fmt.Sprintf(`voxt-facts:{"op":"open","origin":%q,"account":"","known":%t}`, origin, known)
}

func clickFacts(origin, account, control string) string {
	return fmt.Sprintf(`voxt-facts:{"op":"click","origin":%q,"account":%q,"known":true,"control":{"acts":false,"submits":false,"secret":false,"harmless":true,"sure":false,"saves":false,"element":"3","label":"Next"%s}}`, origin, account, control)
}

func signInFacts(origin, account, stage string) string {
	return fmt.Sprintf(`voxt-facts:{"op":"sign_in","origin":%q,"account":%q,"stage":%q}`, origin, account, stage)
}

// factsSession is a Session at work whose plugin answers every message, and
// whose jobs run when the test asks for them.
type factsSession struct {
	t   *testing.T
	s   *Session
	out bytes.Buffer // to the runtime
	rpc int

	mu     sync.Mutex
	heard  []map[string]any // by the plugin
	refuse string           // the method it does not carry out
}

func newFactsSession(t *testing.T, cfg Config) *factsSession {
	f := &factsSession{t: t, s: New(cfg)}
	f.s.snap.State = Working
	dir, err := os.MkdirTemp("", "voxt") // a socket's path is short
	if err != nil {
		t.Fatal(err)
	}
	l, err := net.Listen("unix", filepath.Join(dir, "s"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _, _ = l.Close(), os.RemoveAll(dir) })
	go func() {
		for {
			c, err := l.Accept()
			if err != nil {
				return
			}
			var m map[string]any
			_ = json.NewDecoder(c).Decode(&m)
			f.mu.Lock()
			f.heard = append(f.heard, m)
			_ = json.NewEncoder(c).Encode(map[string]bool{"ok": m["method"] != f.refuse})
			f.mu.Unlock()
			_ = c.Close()
		}
	}()
	f.s.p = &process{conn: newConn(&f.out), dir: dir}
	return f
}

func (f *factsSession) ask(session, call, tool, input, reason string) {
	f.t.Helper()
	f.s.used(session, call, tool, input, true)
	f.again(session, call, tool, reason)
}

// again asks once more in a call that runs already.
func (f *factsSession) again(session, call, tool, reason string) {
	f.t.Helper()
	params, err := json.Marshal(map[string]string{"sessionId": session, "callId": call, "toolName": tool, "reason": reason})
	if err != nil {
		f.t.Fatal(err)
	}
	f.out.Reset()
	f.rpc++
	f.s.askPermission(f.s.p, incoming{ID: json.RawMessage(strconv.Itoa(f.rpc)), Params: params})
}

// open asks for a page and reports whether the user had to answer.
func (f *factsSession) open(call, origin string, known bool) bool {
	f.t.Helper()
	f.ask("main", call, "voxt_browser", `{"action":"open","url":"`+origin+`/`+call+`"}`, openFacts(origin, known))
	asked := slices.ContainsFunc(f.s.Snapshot().Asks, func(a Ask) bool { return a.Step.ID == call })
	if !asked && !strings.Contains(f.out.String(), "allowed-once") {
		f.t.Fatalf("%s at %s: %s", call, origin, f.out.String())
	}
	return asked
}

// answer gives the user's answer to the only card, and waits until it is
// carried out.
func (f *factsSession) answer(yes, turn bool) {
	f.t.Helper()
	id := f.s.Snapshot().Asks[0].ID
	var err error
	if turn {
		err = f.s.AllowMore(id)
	} else {
		err = f.s.Allow(id, yes)
	}
	if err != nil {
		f.t.Fatal(err)
	}
	f.wait()
}

// result ends a call with an error, done as it says.
func (f *factsSession) result(call, text string) { f.done(call, text, true) }

func (f *factsSession) done(call, text string, failed bool) {
	var e event
	e.SessionID, e.Event.Type = "main", "tool/result"
	e.Event.Data.Message = words{ToolCallID: call, IsError: failed, Content: content(text)}
	f.s.take(e)
}

func (f *factsSession) wait() {
	done := make(chan struct{})
	f.s.do(func() { close(done) })
	<-done
}

func (f *factsSession) said(method string) (texts []string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	for _, m := range f.heard {
		if m["method"] == method {
			texts = append(texts, fmt.Sprint(m["text"]))
		}
	}
	return texts
}

func TestFactsAreStrict(t *testing.T) {
	good := openFacts("https://example.org", true)
	if f, ok := parseFacts(good); !ok || f.Op != "open" || !f.Known {
		t.Fatalf("%+v", f)
	}
	mail := `voxt-facts:{"op":"mail_send","origin":"https://example.org","account":"","mail":{"from":"a+test@example.invalid","to":"a","cc":"","bcc":"","subject":"","body":"Hello"}}`
	for _, good := range []string{mail, clickFacts("https://example.org", "", "")} {
		if _, ok := parseFacts(good); !ok {
			t.Errorf("refused %s", good)
		}
	}
	for _, bad := range []string{
		"", good[1:], good + "{}", good[:len(good)-1],
		strings.Replace(good, `"op":"open"`, `"op":"drag"`, 1),
		strings.Replace(good, `,"known":true`, "", 1),
		strings.Replace(good, `"known":true`, `"known":null`, 1),
		strings.Replace(good, `"known":true`, `"known":"no"`, 1),
		strings.Replace(good, `"known":true`, `"known":true,"allowed":true`, 1),
		strings.Replace(good, `"known"`, `"Known"`, 1),
		strings.Replace(good, "example.org", strings.Repeat("a", maxFacts), 1),
		clickFacts("https://example.org", "", `,"hidden":true`),
		clickFacts("https://example.org", "", `,"label":""`),
		signInFacts("https://example.org", "once:1", "late"),
		strings.Replace(mail, "a+test@example.invalid", "", 1),
		strings.Replace(mail, "a+test@example.invalid", "a@x.invalid,b@x.invalid", 1),
		strings.Replace(mail, "a+test@example.invalid", `a@x.invalid\n`, 1),
		strings.Replace(mail, `"to":"a"`, `"to":"a\nb"`, 1),
		strings.Replace(mail, `"to":"a"`, `"to":" "`, 1),
	} {
		if f, ok := parseFacts(bad); ok {
			t.Errorf("accepted %.200s: %+v", bad, f)
		}
	}
}

// The plugin's word counts only for the call it was given about.
func TestFactsFitTheCall(t *testing.T) {
	const site = "https://example.org"
	call := func(action, url, more string) string {
		return `{"action":"` + action + `","url":"` + url + `","description":"x"` + more + `}`
	}
	signIn := func(origin, stage string) string { return signInFacts(origin, "once:1", stage) }
	read := strings.Replace(openFacts(site, true), `"open"`, `"read"`, 1)
	control := `,"element":"3","label":"Next"`
	mail := `voxt-facts:{"op":"mail_send","origin":"https://example.org","account":"","mail":{"from":"a@example.invalid","to":"a","cc":"","bcc":"","subject":"","body":"Hello"}}`
	for _, tc := range []struct {
		name, input, reason string
		want                bool
	}{
		{"open", call("open", site+"/a", ""), openFacts(site, true), true},
		{"default port", call("open", "https://EXAMPLE.org:443/a", ""), openFacts(site, true), true},
		{"local", call("open", "http://localhost:8200/a", ""), openFacts("http://localhost:8200", true), true},
		{"read", call("read", site+"/a", ""), read, true},
		{"read of the page just opened", call("open", site+"/a", ""), read, true},
		{"first part", call("read", site+"/a", `,"part":"1"`), read, true},
		{"read of a click", call("click", site+"/a", control), read, false},
		{"open that says it changes nothing", call("open", site+"/a", `,"changes":"no"`), openFacts(site, true), true},
		{"open with a label", call("open", site+"/a", `,"label":"x"`), openFacts(site, true), false},
		{"open of a read", call("read", site+"/a", ""), openFacts(site, true), false},
		{"other site", call("open", "https://example.com/a", ""), openFacts(site, true), false},
		{"suffix", call("open", site+".evil.invalid/a", ""), openFacts(site, true), false},
		{"other port", call("open", site+":8443/a", ""), openFacts(site, true), false},
		{"credentials", call("open", "https://user@example.org/a", ""), openFacts(site, true), false},
		{"no origin", call("open", site+"/a", ""), openFacts("example.org", true), false},
		{"path for an origin", call("open", site+"/a", ""), openFacts(site+"/a", true), false},
		{"twice", `{"action":"click",` + call("open", site+"/a", "")[1:], openFacts(site, true), false},
		{"unknown field", call("open", site+"/a", `,"target":"x"`), openFacts(site, true), false},
		{"cut", call("open", site+"/a", "")[1:], openFacts(site, true), false},
		{"trailing", call("open", site+"/a", "") + "{}", openFacts(site, true), false},
		{"click", call("click", site+"/a", control+`,"changes":"yes"`), clickFacts(site, "", ""), true},
		{"click without a control", call("click", site+"/a", ""), clickFacts(site, "", ""), false},
		{"fill as a click", call("fill", site+"/a", control+`,"value":"x"`), clickFacts(site, "", ""), false},
		{"mail", call("click", site+"/a", control), mail, true},
		{"mail of a read", call("read", site+"/a", ""), mail, false},
		{"sign-in", call("sign_in", site+"/a", ""), signIn(site, "ask"), true},
		{"sign-in elsewhere", call("sign_in", site+"/a", ""), signIn("https://login.example.com", "ask"), false},
		{"signed in elsewhere", call("sign_in", site+"/a", ""), signIn("https://login.example.com", "done"), true},
		{"sign-in of an open", call("open", site+"/a", ""), signIn(site, "ask"), false},
		{"sign-in with a query", call("sign_in", site+"/?list=4", ""), signIn(site, "ask"), false},
		{"sign-in in the clear", call("sign_in", "http://example.org/", ""), signIn("http://example.org", "ask"), false},
		{"sign-in as Chrome does not write it", call("sign_in", "https://\u0430pp.example.org/", ""), signIn("https://xn--pp-8ed.example.org", "ask"), false},
	} {
		a := Ask{Matched: true, Step: Step{Tool: "voxt_browser", Input: tc.input}}
		if got := a.takeFacts(tc.reason); got != tc.want {
			t.Errorf("%s: %t %+v", tc.name, got, a.Facts)
		}
	}
}

func TestWhatFactsMean(t *testing.T) {
	const site, input = "https://example.org", `{"action":"click","url":"https://example.org/a","element":"3","label":"Next"}`
	for _, tc := range []struct {
		name, account, control string
		line, clear            bool
	}{
		{"harmless", "", "", false, true},
		{"not said to be", "", `,"harmless":false`, false, false},
		{"signed in", "once:1", "", false, false},
		{"signed in and recognised", "once:1", `,"sure":true`, false, true},
		{"acts", "", `,"acts":true`, true, true},
		{"submits", "", `,"submits":true`, true, true},
		{"secret", "", `,"secret":true`, true, true},
	} {
		a := Ask{Matched: true, Step: Step{Tool: "voxt_browser", Input: input}}
		// A later value of the same name counts, for one field of the control.
		if !a.takeFacts(clickFacts(site, tc.account, tc.control)) || a.Facts.Line != tc.line || a.Facts.Clear != tc.clear || !a.Facts.Whole || a.Facts.Place != (trust.Place{Key: site, Account: tc.account}) {
			t.Errorf("%s: %+v", tc.name, a.Facts)
		}
	}
	local := Ask{Matched: true, Step: Step{Tool: "voxt_browser", Input: `{"action":"open","url":"http://localhost:3000/"}`}}
	if !local.takeFacts(openFacts("http://localhost:3000", true)) || local.Facts.Whole {
		t.Errorf("a local page can be allowed for the turn: %+v", local.Facts)
	}
}

// Signing in, paying and the safety of an account ask on every page, whatever
// the user named or allowed.
func TestSensitivePagesAlwaysAsk(t *testing.T) {
	const site = "https://example.org"
	for path, want := range map[string]bool{
		"/payment": true, "/billing": true, "/account/security": true, "/password": true, "/passkey": true, "/verify": true, "/mfa": true, "/otp": true, "/checkout": true, "/login": true,
		"/?token=demo": true, "/#/payment": true, "/%70ayment": true, "/?next=%2Fbilling": true, "/": false, "/authors": false, "/orders/5": false, "/?q=lamp": false,
	} {
		step := func(action, more, facts string) *Ask {
			a := &Ask{Matched: true, Step: Step{Tool: "voxt_browser", Input: `{"action":"` + action + `","url":"` + site + path + `"` + more + `}`}}
			if !a.takeFacts(facts) {
				t.Fatal("refused", action, path)
			}
			return a
		}
		read := strings.Replace(openFacts(site, true), `"open"`, `"read"`, 1)
		for _, a := range []*Ask{step("open", "", openFacts(site, true)), step("read", "", read), step("click", `,"element":"3"`, clickFacts(site, "", ""))} {
			task := trust.New()
			task.Begin("Read " + site + "/ and go on")
			task.Granting()(a.Facts.Place)
			if got := task.Decide(a.Facts).Do == trust.Ask; got != want {
				t.Errorf("%s %s: asks %t", a.Op, path, got)
			}
		}
	}
}

// What a page can save as it is typed asks once for that page, besides the site.
func TestTypingThatSavesAsksForThePage(t *testing.T) {
	const account = "once:1"
	fill := func(path, control string) trust.Facts {
		a := Ask{Matched: true, Step: Step{Tool: "voxt_browser", Input: `{"action":"fill","url":"https://example.org` + path + `","element":"3","value":"x"}`}}
		if !a.takeFacts(strings.Replace(clickFacts("https://example.org", account, control), `"click"`, `"fill"`, 1)) {
			t.Fatal("refused", path)
		}
		return a.Facts
	}
	const saves = `,"saves":true`
	task := trust.New()
	first := fill("/notes/1?tab=2#a", saves)
	task.Granting()(first.Place)
	if v := task.Decide(first); v.Do != trust.Ask || !v.Offer || !v.Page {
		t.Fatalf("%+v", v)
	}
	if v := task.Decide(fill("/notes/1", `,"sure":true`)); v.Do != trust.Allow {
		t.Fatalf("a field of a form that is sent asks: %+v", v)
	}
	task.Granting()(first.Page)
	for path, want := range map[string]trust.Do{"/notes/1": trust.Allow, "/notes/1?tab=3#b": trust.Allow, "/notes/2": trust.Ask, "/": trust.Ask} {
		if v := task.Decide(fill(path, saves+`,"harmless":false`)); v.Do != want {
			t.Errorf("%s: %+v", path, v)
		}
	}
	if v := task.Decide(fill("/notes/1", saves+`,"secret":true`)); v.Do != trust.Ask || v.Offer {
		t.Errorf("a secret: %+v", v)
	}
}

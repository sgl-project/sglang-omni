//go:build !windows

package harness

import (
	"encoding/json"
	"net"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/chromebridge"
	"github.com/sgl-project/sglang-omni/Voxt/internal/trust"
)

// chromeHost is a host of the extension that writes down its orders.
type chromeHost struct {
	mu     sync.Mutex
	orders []string
}

func startChromeHost(t *testing.T) *chromeHost {
	t.Helper()
	home, err := os.MkdirTemp("/tmp", "vh-") // a socket's path must be short
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.RemoveAll(home) })
	t.Setenv("HOME", home)
	dir, err := chromebridge.Dir()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "control"), []byte("word"), 0o600); err != nil {
		t.Fatal(err)
	}
	ln, err := net.Listen("unix", filepath.Join(dir, "bridge.sock"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ln.Close() })
	h := &chromeHost{}
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			var o struct{ Token, Method, Session, Origin, Account string }
			ok := json.NewDecoder(c).Decode(&o) == nil && o.Token == "word" && o.Account != "gone"
			h.mu.Lock()
			h.orders = append(h.orders, strings.Join(strings.Fields(o.Method+" "+o.Session+" "+o.Origin+" "+o.Account), " "))
			h.mu.Unlock()
			_ = json.NewEncoder(c).Encode(map[string]bool{"ok": ok})
			c.Close()
		}
	}()
	return h
}

func (h *chromeHost) took() []string {
	h.mu.Lock()
	defer h.mu.Unlock()
	orders := h.orders
	h.orders = nil
	return orders
}

func inChrome(facts, account string) string {
	return strings.Replace(facts, `"account":""`, `"account":"chrome:`+account+`"`, 1)
}

// A site in the user's own Chrome gets Voxt's card, and Chrome a grant for one
// step at a time.
func TestOwnChromeUsesVoxtCard(t *testing.T) {
	host := startChromeHost(t)
	f := atWork(t)
	f.s.chrome.session = "session"
	const input = `{"action":"sign_in","url":"https://a.example.org/x"}`
	open := inChrome(openFacts(siteA, true), "one")
	f.ask("main", "1", "voxt_browser", input, open)
	asks := f.s.Snapshot().Asks
	if len(asks) != 1 || asks[0].Facts.Line || !asks[0].Verdict.Offer || len(host.took()) != 0 {
		t.Fatalf("%+v", asks)
	}
	f.answer(true, true)
	grant := "grant session " + siteA + " one"
	if got := host.took(); !slices.Equal(got, []string{grant}) || !strings.Contains(f.out.String(), "allowed") {
		t.Fatalf("%q %s", got, f.out.String())
	}
	// The page of that same step, now without a card.
	f.again("main", "1", "voxt_browser", strings.Replace(open, `"open"`, `"read"`, 1))
	f.done("another", "", false)
	f.done("1", "", false)
	if got := host.took(); !slices.Equal(got, []string{grant, "end session"}) || len(f.s.Snapshot().Asks) != 0 {
		t.Fatalf("%q %+v", got, f.s.Snapshot().Asks)
	}
	// Another site, another Chrome and a signed-out page are other places.
	for call, facts := range map[string]string{"2": inChrome(openFacts(siteB, true), "one"), "3": inChrome(openFacts(siteA, true), "two"), "4": openFacts(siteA, true)} {
		site := siteA
		if call == "2" {
			site = siteB
		}
		f.ask("main", call, "voxt_browser", `{"action":"open","url":"`+site+`/x"}`, facts)
		if len(f.s.Snapshot().Asks) != 1 {
			t.Fatalf("%s did not ask", facts)
		}
		f.answer(false, false)
		f.s.trust.Begin("") // three refusals in one turn would end it
	}
	if got := host.took(); len(got) != 0 {
		t.Fatalf("a refusal went to Chrome: %q", got)
	}
	// A follow-up has pages of its own and does not ask again for a site allowed for the task.
	f.s.trust.Begin("go on")
	f.ask("main", "5", "voxt_browser", input, open)
	f.done("5", "", false)
	if got := host.took(); !slices.Equal(got, []string{grant, "end session"}) || len(f.s.Snapshot().Asks) != 0 {
		t.Fatalf("%q %+v", got, f.s.Snapshot().Asks)
	}
	// Stop ends what runs there.
	f.s.Stop()
	f.wait()
	if got := host.took(); !slices.Equal(got, []string{"revoke session"}) {
		t.Fatalf("%q", got)
	}
}

// A site that the user names opens and reads in their Chrome without a card.
// The first click there asks for the site, and so does an address that the
// task made up or a sign-in that Voxt saved.
func TestOwnChromeOpensANamedSite(t *testing.T) {
	host := startChromeHost(t)
	f := atWork(t)
	f.s.chrome.session = "session"
	f.s.trust.Begin("Read https://a.example.org/x in my Chrome")
	const input = `{"action":"open","url":"https://a.example.org/x"}`
	open := inChrome(openFacts(siteA, true), "one")
	f.ask("main", "1", "voxt_browser", input, open)
	f.again("main", "1", "voxt_browser", strings.Replace(open, `"open"`, `"read"`, 1))
	f.done("1", "", false)
	if got := host.took(); len(got) == 0 || got[0] != "grant session "+siteA+" one" || got[len(got)-1] != "end session" || len(f.s.Snapshot().Asks) != 0 {
		t.Fatalf("%q %+v", got, f.s.Snapshot().Asks)
	}
	for call, step := range map[string][2]string{
		"2": {`{"action":"click","url":"https://a.example.org/x","element":"3","label":"Next","changes":"no"}`, inChrome(clickFacts(siteA, "", ""), "one")},
		"3": {input, inChrome(openFacts(siteA, false), "one")},
		"4": {input, strings.Replace(openFacts(siteA, true), `"account":""`, `"account":"some-saved-id"`, 1)},
		"5": {`{"action":"open","url":"` + siteB + `/x"}`, inChrome(openFacts(siteB, true), "one")},
	} {
		f.ask("main", call, "voxt_browser", step[0], step[1])
		if asks := f.s.Snapshot().Asks; len(asks) != 1 || !asks[0].Verdict.Offer {
			t.Fatalf("%s: %+v", call, asks)
		}
		f.answer(false, false)
		f.s.trust.Begin("") // three refusals in one turn would end it
	}
	if got := host.took(); len(got) != 0 {
		t.Fatalf("Chrome was granted %q", got)
	}
}

func TestChromeThatTakesNoGrant(t *testing.T) {
	startChromeHost(t)
	f := atWork(t)
	f.s.chrome.session = "session"
	const input = `{"action":"open","url":"https://a.example.org/x"}`
	for _, granted := range []bool{false, true} {
		f.out.Reset()
		if granted {
			f.s.trust.Granting()(trust.Place{Key: siteA, Account: "chrome:gone"})
		}
		f.ask("main", map[bool]string{false: "1", true: "2"}[granted], "voxt_browser", input, inChrome(openFacts(siteA, true), "gone"))
		if !granted {
			f.answer(true, true)
		}
		if why := f.said("why"); !strings.Contains(f.out.String(), "rejected") || strings.Contains(f.out.String(), "allowed") || why[len(why)-1] != whyNoChrome {
			t.Fatalf("%s %q", f.out.String(), why)
		}
	}
}

// Only in the user's own Chrome does a sign-in need no window of its own.
func TestSignInOpensOnlyInOwnChrome(t *testing.T) {
	for account, want := range map[string]bool{"": false, "once:some-new-id": false, "some-saved-id": false, "chrome:one": true} {
		a := Ask{Matched: true, Step: Step{Tool: "voxt_browser", Input: `{"action":"sign_in","url":"https://a.example.org/x"}`}}
		if got := a.takeFacts(strings.Replace(openFacts(siteA, true), `"account":""`, `"account":"`+account+`"`, 1)); got != want {
			t.Errorf("%q: %v", account, got)
		}
	}
}

// There the user can be asked to sign in on the way, also by a plain open.
func TestAskToSignInInOwnChrome(t *testing.T) {
	for _, tc := range []struct {
		action, account, stage string
		want                   bool
	}{
		{"open", "chrome:one", "ask", true}, {"sign_in", "chrome:one", "ask", true}, {"open", "chrome:one", "done", true}, {"sign_in", "chrome:one", "done", true},
		{"open", "chrome:one", "again", false}, {"read", "chrome:one", "ask", false}, {"open", "some-saved-id", "ask", false}, {"open", "", "ask", false},
	} {
		a := Ask{Matched: true, Step: Step{Tool: "voxt_browser", Input: `{"action":"` + tc.action + `","url":"https://a.example.org/x?q=1"}`}}
		if got := a.takeFacts(signInFacts(siteA, tc.account, tc.stage)); got != tc.want || got && !a.Facts.Line {
			t.Errorf("%+v: %v %+v", tc, got, a.Facts)
		}
	}
}

func TestOwnChromePreflight(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	check := func(connected string) {
		for _, tc := range []struct{ words, account, want string }{
			{"Check Gmail in my Chrome", "", connected},
			{"请用我的 Chrome 打开 Gmail", "", connected},
			{"Check my Outlook inbox", "chrome", strings.Replace(connected, "missing", "mailbox", 1)},
			{"Check my Outlook inbox", "", ""},
			{"Use Chrome to open https://example.org/?q=x", "chrome", ""},
			{"Open https://example.org/ and do not fill the form", "chrome", ""},
			{"请用 Safari 打开 http://example.org/", "chrome", ""},
			{"Translate 'Check Gmail' into French", "chrome", ""},
		} {
			if got := BrowserProblem(tc.words, true, tc.account); got != tc.want {
				t.Errorf("%q with %q: %q", tc.words, tc.account, got)
			}
		}
	}
	check("missing")
	startChromeHost(t)
	check("")
}

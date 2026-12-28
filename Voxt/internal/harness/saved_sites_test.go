package harness

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/trust"
)

const savedID = "0b7c9a52-saved"

// taskBrowser makes profile folders in a home of its own.
func taskBrowser(t *testing.T, names ...string) string {
	t.Helper()
	home := t.TempDir()
	t.Setenv("HOME", home)
	root := filepath.Join(home, "Library", "Application Support", "Voxt", "TaskBrowser")
	for _, name := range names {
		if err := os.MkdirAll(filepath.Join(root, name, "Default"), 0o700); err != nil {
			t.Fatal(err)
		}
	}
	return root
}

func TestSavedSites(t *testing.T) {
	taskBrowser(t)
	if sites, err := SavedSites(); err != nil || sites != nil {
		t.Fatal("no browser yet:", sites, err)
	}
	root := taskBrowser(t, "outlook.com", "news.example", "old.example", "temporary-x")
	if err := errors.Join(RememberSite("outlook.com", savedID, []string{"outlook.com"}), RememberSite("news.example", "news-id-1", []string{"news.example", "sso.example"})); err != nil {
		t.Fatal(err)
	}
	// A host has one profile only. A bad one is not written.
	if err := RememberSite("outlook.com", savedID, []string{"outlook.live.com", "outlook.com", "sso.example", "../x", ""}); err != nil {
		t.Fatal(err)
	}
	want := []SavedSite{{"news.example", "news-id-1", []string{"news.example", "sso.example"}}, {"old.example", "", nil}, {"outlook.com", savedID, []string{"outlook.com", "outlook.live.com"}}}
	sites, err := SavedSites()
	if fmt.Sprint(sites) != fmt.Sprint(want) || err != nil {
		t.Fatal(sites, err)
	}
	info, err := os.Stat(filepath.Join(root, "outlook.com", siteFile))
	if err != nil || info.Mode().Perm() != 0o600 {
		t.Fatal(info, err)
	}
	for _, bad := range [][2]string{{"..", savedID}, {"outlook.com/x", savedID}, {"outlook.com", "once:1"}, {"outlook.com", "another-id"}, {"gone.example", savedID}} {
		if RememberSite(bad[0], bad[1], []string{"a.example"}) == nil {
			t.Error("saved", bad)
		}
	}
}

func TestForgetSite(t *testing.T) {
	root := taskBrowser(t, "outlook.com", "news.example")
	for _, name := range []string{"outlook.com", "news.example"} {
		if err := RememberSite(name, savedID, []string{name}); err != nil {
			t.Fatal(err)
		}
	}
	lock, err := os.OpenFile(filepath.Join(root, "outlook.com.lock"), os.O_RDWR|os.O_CREATE, 0o600)
	if err != nil {
		t.Fatal(err)
	}
	if err := tryLock(lock); err != nil {
		t.Fatal(err)
	}
	if err := ForgetSite("outlook.com"); !errors.Is(err, ErrSiteBusy) {
		t.Fatal("forgot a sign-in in use:", err)
	}
	lock.Close()
	// Chrome is still there without the task that started it.
	owner := filepath.Join(root, "outlook.com", "SingletonLock")
	if err := os.Symlink(fmt.Sprint("a-mac.local-", os.Getpid()), owner); err != nil {
		t.Fatal(err)
	}
	if err := ForgetSite("outlook.com"); !errors.Is(err, ErrSiteBusy) {
		t.Fatal("forgot a sign-in that Chrome has open:", err)
	}
	os.Remove(owner)
	for _, name := range []string{"..", "", "outlook.com/../news.example"} {
		if ForgetSite(name) == nil {
			t.Error("forgot", name)
		}
	}
	if err := ForgetSite("outlook.com"); err != nil {
		t.Fatal(err)
	}
	left, err := filepath.Glob(filepath.Join(root, "*"))
	if err != nil || !slices.Equal(left, []string{filepath.Join(root, "news.example")}) {
		t.Fatal(left, err)
	}
	if _, err := os.Stat(filepath.Join(root, "news.example", "Default")); err != nil {
		t.Fatal(err)
	}
}

// A sign-in is saved when its step ends, if the user chose so and it worked. That
// allows nothing at the site.
func TestSignInIsSavedOnlyIfItWorked(t *testing.T) {
	const site, login = "https://app.example", "https://login.example"
	for _, tc := range []struct {
		name         string
		keep, cancel bool
		want         string // the hosts that were saved
	}{
		{"kept", true, false, "[app.example]"},
		{"for now", false, false, "[]"},
		{"cancelled", true, true, "[]"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			taskBrowser(t, "app.example")
			f := atWork(t)
			account := "once:" + savedID
			f.ask("main", "in", "voxt_browser", `{"action":"sign_in","url":"https://app.example/","description":"x"}`, signInFacts(site, account, "ask"))
			f.answer(true, tc.keep)
			if tc.keep {
				account = savedID
			}
			saved := func() string {
				sites, err := SavedSites()
				if err != nil || len(sites) != 1 {
					t.Fatal(sites, err)
				}
				return fmt.Sprint(sites[0].Hosts)
			}
			f.again("main", "in", "voxt_browser", signInFacts(login, account, "done"))
			f.answer(!tc.cancel, !tc.cancel) // only the first card can keep it
			if got := len(f.said("remember")); got != map[bool]int{true: 1}[tc.keep] {
				t.Fatalf("told the plugin %d times", got)
			}
			if got := saved(); got != "[]" {
				t.Fatal("saved before it worked:", got)
			}
			f.done("in", "", tc.cancel)
			if got := saved(); got != tc.want {
				t.Fatalf("saved %s", got)
			}
			for _, origin := range []string{site, login} {
				f.ask("main", origin, "voxt_browser", `{"action":"open","url":"`+origin+`/a"}`, withAccount(openFacts(origin, true), account))
			}
			if asks := f.s.Snapshot().Asks; len(asks) != 2 {
				t.Fatalf("%+v", asks)
			}
		})
	}
}

// Without the plugin's word the sign-in would not be kept: do not start it.
func TestSignInNeedsThePluginToKeepIt(t *testing.T) {
	f := atWork(t)
	f.refuse = "remember"
	f.ask("main", "in", "voxt_browser", `{"action":"sign_in","url":"https://app.example/"}`, signInFacts("https://app.example", "once:"+savedID, "ask"))
	if f.answer(true, true); !strings.Contains(f.out.String(), "rejected") {
		t.Fatal(f.out.String())
	}
}

// A saved sign-in covers another host once the user allowed it there for more than a step.
func TestSavedSignInLearnsAHost(t *testing.T) {
	taskBrowser(t, "outlook.com")
	if err := RememberSite("outlook.com", savedID, []string{"outlook.com"}); err != nil {
		t.Fatal(err)
	}
	f := atWork(t)
	open := func(call, host, account string, yes, turn bool) string {
		f.ask("main", call, "voxt_browser", `{"action":"open","url":"https://`+host+`/a"}`, withAccount(openFacts("https://"+host, true), account))
		f.answer(yes, turn)
		sites, err := SavedSites()
		if err != nil {
			t.Fatal(err)
		}
		return fmt.Sprint(sites[0].Hosts)
	}
	for _, got := range []string{
		open("1", "a.example", savedID, false, false), open("2", "b.example", "", true, true), open("3", "c.example", "once:x", true, true),
		open("4", "d.example", "unknown-id", true, true), open("5", "outlook.live.com", savedID, true, false),
	} {
		if got != "[outlook.com]" {
			t.Fatal(got)
		}
	}
	if got := open("6", "outlook.live.com", savedID, true, true); got != "[outlook.com outlook.live.com]" {
		t.Fatal(got)
	}
}

func TestStepTellsWhoseSignInItUses(t *testing.T) {
	f := atWork(t)
	f.ask("main", "a", "voxt_browser", `{"action":"open","url":"https://a.example.org/x"}`, withAccount(openFacts(siteA, true), savedID))
	f.answer(false, false)
	if step := f.s.Snapshot().Steps[0]; step.Account != "a.example.org" || !step.Denied {
		t.Fatalf("%+v", step)
	}
}

// With a saved sign-in the user allows a site for the turn. What sends, and what
// Voxt does not recognise, still asks.
func TestSavedSignInStillAsksBeforeSending(t *testing.T) {
	f := atWork(t)
	const open = `{"action":"open","url":"https://a.example.org/x"}`
	f.ask("main", "1", "voxt_browser", open, withAccount(openFacts(siteA, true), savedID))
	f.answer(true, true)
	click := func(call, control string) []Ask {
		f.ask("main", call, "voxt_browser", `{"action":"click","url":"https://a.example.org/x","element":"3"}`, clickFacts(siteA, savedID, control))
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
	if f.ask("main", "6", "voxt_browser", open, withAccount(openFacts(siteA, true), savedID)); len(f.s.Snapshot().Asks) != 0 {
		t.Fatal("a follow-up asked again for the saved sign-in")
	}
	f.s.trust = trust.New()
	if f.ask("main", "7", "voxt_browser", open, withAccount(openFacts(siteA, true), savedID)); len(f.s.Snapshot().Asks) != 1 {
		t.Fatal("the choice for the saved sign-in outlived the task")
	}
}

func withAccount(facts, account string) string {
	return strings.Replace(facts, `"account":""`, `"account":"`+account+`"`, 1)
}

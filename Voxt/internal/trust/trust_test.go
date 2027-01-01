package trust

import (
	"fmt"
	"testing"
)

const siteA, siteB = "https://a.com", "https://b.com"

func at(origin string) Facts {
	return Facts{Verified: true, Place: Place{Key: origin}, Whole: true, Reads: true, Clear: true, Known: true, Step: origin}
}

// Every combination of the facts and of what was granted and refused.
func TestTheLineHoldsInEveryCombination(t *testing.T) {
	allowed := 0
	for bits := range 1 << 11 {
		b := func(i int) bool { return bits>>i&1 == 1 }
		f := Facts{Verified: b(0), Place: Place{Key: siteA}, Line: b(1), Whole: b(2), Reads: b(3), Clear: b(4), Known: b(5), Step: "s"}
		if b(6) {
			f.Place.Account = "p1"
		}
		task := New()
		task.granted[f.Place], task.named[siteA], task.refused["s"], task.away[f.Place] = b(7), b(8), b(9), b(10)
		v := task.Decide(f)
		granted := b(7) || b(8) && f.Reads
		refuse := !f.Verified || b(9) || b(10) && !b(7) && !(b(8) && f.Reads && f.Known)
		want := Ask
		if refuse {
			want = Refuse
		} else if granted && !f.Line && f.Clear && f.Known {
			want = Allow
			allowed++
		}
		if v.Do != want || (v.Why != "") != refuse || v.Offer != (want == Ask && !f.Line && !b(7) && f.Whole) {
			t.Fatalf("%+v with granted %t, named %t, refused %t, away %t: %+v", f, b(7), b(8), b(9), b(10), v)
		}
	}
	if allowed == 0 {
		t.Fatal("nothing is ever automatic")
	}
}

func TestSites(t *testing.T) {
	for raw, want := range map[string]string{
		"https://A.com/x": "https://a.com true", "https://a.com:443/": "https://a.com true", "https://a.com:8443/": "https://a.com:8443 true",
		"https://b.a.com": "https://b.a.com true", "https://a.com.": "https://a.com. false", "http://a.com:80": "http://a.com false",
		"https://127.0.0.1/": "https://127.0.0.1 false", "http://localhost:3000": "http://localhost:3000 false", "https://[::1]:443/": "https://[::1] false",
		"https://nas.local": "https://nas.local false", "https://a.com@evil.com/": " false", "https://xn--pple-43d.com/": "https://xn--pple-43d.com true",
		"https://a.com\\@evil.com": " false", "ftp://a.com": " false", "a.com": " false",
	} {
		origin, public := SiteOf(raw)
		if got := fmt.Sprint(origin, " ", public); got != want {
			t.Errorf("%s: %q want %q", raw, got, want)
		}
	}
}

func TestGrantsEnd(t *testing.T) {
	task := New()
	allowed := func(origin string) bool { return task.Decide(at(origin)).Do == Allow }
	task.Granting()(at(siteA).Place)
	task.Granting()(at(siteB).Place)
	if !allowed(siteA) || !allowed(siteB) || allowed("https://c.com") {
		t.Fatal("grants do not hold for their sites alone")
	}
	other := at(siteA)
	other.Place.Account = "p1"
	if task.Decide(other).Do != Ask {
		t.Fatal("a grant without an account covers one")
	}
	mail := at("com.apple.mail")
	task.Granting()(mail.Place)
	if task.Begin("go on"); !allowed(siteA) || task.Decide(mail).Do != Ask {
		t.Fatal("a site holds for the task, an app for the turn")
	}
	if New().Decide(at(siteA)).Do != Ask {
		t.Fatal("another task")
	}
	late := task.Granting()
	task.Revoke()
	if late(at(siteA).Place); allowed(siteA) || task.Holds() {
		t.Fatal("an answer from before the revocation granted")
	}
}

// The user's own words name a site to read. The page it leads to does not.
func TestNamedSites(t *testing.T) {
	task := New()
	task.Begin("看看 https://a.com/list，再和 https://b.com/?next=https://c.com 比较。http://d.com")
	for origin, want := range map[string]Do{siteA: Allow, siteB: Ask, "https://c.com": Ask, "http://d.com": Ask} {
		if got := task.Decide(at(origin)).Do; got != want {
			t.Errorf("%s: %v", origin, got)
		}
	}
	task.More("and https://e.com/x")
	if task.Decide(at("https://e.com")).Do != Allow || !task.Holds() {
		t.Error("a follow-up names no site")
	}
	if task.Revoke(); task.Holds() || task.Decide(at("https://e.com")).Do != Ask {
		t.Error("a named site cannot be revoked")
	}
	if task.Begin("go on"); task.Decide(at(siteA)).Do != Ask {
		t.Error("a revoked site came back")
	}
}

func TestRefusalsAreCountedByStep(t *testing.T) {
	task := New()
	if task.Refuse(at("one"), false) != 1 || task.Refuse(at("one"), false) != 1 || task.Refuse(at(siteB), false) != 2 || task.Decide(at(siteB)).Do != Refuse {
		t.Error("counted wrong, or asked again")
	}
	if task.More("try again"); task.Decide(at(siteB)).Do != Ask {
		t.Error("the user cannot ask for it again")
	}
	if task.Refuse(at("three"), false) != 3 {
		t.Error("a follow-up reset the count")
	}
	if task.Begin(""); task.Refuse(at("one"), false) != 1 {
		t.Error("the count outlived the turn")
	}
}

// A card that offers a whole place is refused for the whole place.
func TestRefusedPlace(t *testing.T) {
	task := New()
	other := func(origin string, line bool) Facts {
		f := at(origin)
		f.Reads, f.Line, f.Step = false, line, origin+" other"
		return f
	}
	task.Refuse(at(siteA), true)
	for _, line := range []bool{false, true} {
		if v := task.Decide(other(siteA, line)); v.Do != Refuse || v.Why != Away {
			t.Errorf("%t asked again: %+v", line, v)
		}
	}
	if task.Decide(other(siteB, false)).Do != Ask {
		t.Error("another site was refused too")
	}
	if task.Granting()(at(siteA).Place); task.Decide(other(siteA, false)).Do != Allow || task.Decide(at(siteA)).Do != Allow {
		t.Error("a later grant does not win over an earlier no")
	}
	// A card about one step says nothing about the place.
	task.Refuse(other(siteB, true), false)
	if task.Decide(at(siteB)).Do != Ask {
		t.Error("refusing to submit closed the site")
	}
	// An address that the task made up at a named site is refused like any other, and the named page still opens.
	named := New()
	named.Begin("read https://a.com/x")
	made := at(siteA)
	made.Known, made.Step = false, "made up"
	if v := named.Decide(made); v.Do != Ask || !v.Offer {
		t.Errorf("made up: %+v", v)
	}
	if named.Refuse(made, true); named.Decide(made).Do != Refuse || named.Decide(at(siteA)).Do != Allow {
		t.Error("asked again, or lost the named page")
	}
	// The user's own words open it again.
	task.Refuse(at(siteB), true)
	if task.More("go on"); task.Decide(at(siteB)).Do != Ask {
		t.Error("the user cannot ask for it again")
	}
}

// Typing on a page is a choice of its own. Refusing it does not close the site.
func TestTypingOnAPage(t *testing.T) {
	task, typing := New(), at(siteA)
	typing.Reads, typing.Page, typing.Step = false, Place{Key: siteA + "/note"}, "type"
	if v := task.Decide(typing); v.Do != Ask || !v.Offer || v.Page {
		t.Fatalf("a site that is not allowed: %+v", v)
	}
	task.Granting()(typing.Place)
	if v := task.Decide(typing); v.Do != Ask || !v.Offer || !v.Page {
		t.Fatalf("%+v", v)
	}
	task.Refuse(typing, true)
	typing.Step = "type more"
	if v := task.Decide(typing); v.Do != Refuse || v.Why != Away || task.Decide(at(siteA)).Do != Allow {
		t.Fatalf("%+v", v)
	}
	task.Granting()(typing.Page)
	if task.Decide(typing).Do != Allow {
		t.Fatal("not allowed")
	}
	if typing.Line = true; task.Decide(typing).Do != Ask {
		t.Fatal("the page covers what always asks")
	}
	typing.Line = false
	task.Revoke()
	if task.Decide(typing).Do == Allow {
		t.Fatal("not revoked")
	}
}

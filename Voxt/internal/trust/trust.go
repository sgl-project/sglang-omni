// Package trust decides whether a task may take one step without asking.
// Documents and commands outside the sandbox are not here: the app keeps
// its own rules for them.
package trust

import (
	"maps"
	"net/url"
	"regexp"
	"strings"
	"sync"
)

// Place is what a grant names: the origin of a site, or an app or tool.
// Account tells a browser profile that the user signed in to from another.
type Place struct{ Key, Account string }

// Do is what to do with a step. The zero value asks.
type Do int

const (
	Ask Do = iota
	Allow
	Refuse
)

// Facts describe one step. Whoever fills them states what is so, never
// whether the step may run.
type Facts struct {
	Verified bool // a call of this task whose arguments Voxt could read
	Place    Place
	Line     bool   // it always needs the user's own click, such as to send, buy, delete or sign in
	Whole    bool   // the place can be allowed, not only this step
	Reads    bool   // it only opens or reads, and the user naming the site is enough for that
	Clear    bool   // it only finds, shows or hides something
	Known    bool   // it sends out nothing that the model composed
	Page     Place  // where what is typed can be saved at once: the user allows that for each page, besides the site
	Step     string // identity, for refusals
}

type Verdict struct {
	Do    Do
	Why   string // for Refuse: Unverified, Declined or Away
	Offer bool   // for Ask: the user can allow the place
	Page  bool   // for Offer: only typing on the page, as the site is allowed
}

// Why a step is refused.
const (
	Unverified = "unverified"
	Declined   = "declined" // the user refused this step
	Away       = "away"     // the user refused the place, not only a step at it
)

// Task is what the user allowed in a task, and what they refused since they
// last gave it something to do. Nothing outlives the task or is saved.
type Task struct {
	mu       sync.Mutex
	granted  map[Place]bool
	named    map[string]bool // origins in the user's words
	refused  map[string]bool // steps not asked again until the user says more
	away     map[Place]bool  // the same for a whole place
	declined map[string]bool // every step refused in this turn
	revoked  int             // how often the grants were taken back
}

func New() *Task {
	return &Task{granted: map[Place]bool{}, named: map[string]bool{}, refused: map[string]bool{}, away: map[Place]bool{}, declined: map[string]bool{}}
}

// Begin starts a turn with the user's words. Sites stay allowed.
func (t *Task) Begin(words string) {
	t.EndTurn()
	t.mu.Lock()
	clear(t.declined)
	t.mu.Unlock()
	t.More(words)
}

var addresses = regexp.MustCompile(`(?i)https?://[^\s"'<>，。！？、；：）】」》]+`)

// More takes words the user says during a turn. They can ask again for what
// the user refused, which still counts as refused.
func (t *Task) More(words string) {
	t.mu.Lock()
	defer t.mu.Unlock()
	clear(t.refused)
	clear(t.away)
	for _, raw := range addresses.FindAllString(words, -1) {
		raw = strings.TrimRight(raw, ".,;:!?)]}")
		// A query can carry more than the name of a site.
		if site, public := SiteOf(raw); public && !strings.Contains(raw, "?") {
			t.named[site] = true
		}
	}
}

// Decide is the only place that answers for the user. The order matters:
// refusals, what no grant covers, then what was granted.
func (t *Task) Decide(f Facts) Verdict {
	t.mu.Lock()
	defer t.mu.Unlock()
	named := f.Reads && t.named[f.Place.Key]
	granted := t.granted[f.Place] || named
	switch {
	case !f.Verified:
		return Verdict{Do: Refuse, Why: Unverified}
	case t.refused[f.Step]:
		return Verdict{Do: Refuse, Why: Declined}
	case t.away[f.Place] && !t.granted[f.Place] && !(named && f.Known): // the name goes on only for what needs no card
		return Verdict{Do: Refuse, Why: Away}
	case t.away[f.Page] && !t.granted[f.Page]:
		return Verdict{Do: Refuse, Why: Away}
	case f.Line:
		return Verdict{}
	case !granted:
		return Verdict{Offer: f.Whole}
	case f.Page != Place{} && !t.granted[f.Page]:
		return Verdict{Offer: f.Whole, Page: f.Whole}
	case f.Clear && f.Known:
		return Verdict{Do: Allow}
	}
	// A site that was only named can still be allowed.
	return Verdict{Offer: f.Whole && !t.granted[f.Place]}
}

// Granting is for an answer that the user gives now and that is carried out
// later: a Revoke in between wins.
func (t *Task) Granting() func(Place) {
	t.mu.Lock()
	defer t.mu.Unlock()
	revoked := t.revoked
	return func(p Place) {
		t.mu.Lock()
		defer t.mu.Unlock()
		if t.revoked == revoked {
			t.granted[p] = true
		}
	}
}

// Refuse keeps a step the user refused from being asked again until they say
// more, and tells how many different steps they refused in this turn. If the
// card offered the whole place, that is what they refused, or typing on the
// page if the site was allowed before.
func (t *Task) Refuse(f Facts, offered bool) int {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.declined[f.Step] = true
	if offered && f.Page != (Place{}) && t.granted[f.Place] {
		t.away[f.Page] = true
	} else if offered {
		t.away[f.Place] = true // a later grant wins, also for this step
	} else {
		t.refused[f.Step] = true
	}
	return len(t.declined)
}

// EndTurn ends what holds for a turn only: an app, such as reading Apple Mail.
func (t *Task) EndTurn() {
	t.mu.Lock()
	defer t.mu.Unlock()
	maps.DeleteFunc(t.granted, func(p Place, _ bool) bool { return !strings.Contains(p.Key, "://") })
}

// Holds reports whether a step may run without a card that Revoke would
// bring back.
func (t *Task) Holds() bool {
	t.mu.Lock()
	defer t.mu.Unlock()
	return len(t.granted)+len(t.named) > 0
}

// Revoke takes back what the user granted, and the sites their words named.
func (t *Task) Revoke() {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.revoked++
	clear(t.granted)
	clear(t.named)
}

var publicHost = regexp.MustCompile(`^(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+(?:[a-z]{2,63}|xn--[a-z0-9-]+)$`)

// SiteOf is the exact origin of a page as a browser writes it, "" if it has
// none, and whether it is a public HTTPS site by its name. It never resolves
// the name.
func SiteOf(raw string) (origin string, public bool) {
	u, err := url.Parse(raw)
	if err != nil || u.User != nil || u.Hostname() == "" || u.Scheme != "https" && u.Scheme != "http" || strings.ContainsAny(raw, "\\\r\n\t") {
		return "", false
	}
	host := strings.ToLower(u.Host)
	if port := u.Port(); port == "" || u.Scheme == "https" && port == "443" || u.Scheme == "http" && port == "80" {
		host = strings.TrimSuffix(host, ":"+port)
	}
	name := strings.ToLower(u.Hostname())
	public = u.Scheme == "https" && publicHost.MatchString(name)
	for _, s := range []string{".local", ".internal", ".localhost", ".lan", ".home", ".home.arpa", ".corp"} {
		public = public && !strings.HasSuffix(name, s)
	}
	return u.Scheme + "://" + host, public
}

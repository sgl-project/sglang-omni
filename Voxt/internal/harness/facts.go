package harness

import (
	"cmp"
	"encoding/json"
	"net/url"
	"regexp"
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/trust"
)

const (
	factsPrefix = "voxt-facts:"
	maxFacts    = 64 << 10
)

// facts is what the plugin saw about one browser step. It never says whether
// the step may run.
type facts struct {
	Op      string
	Origin  string
	Account string // the browser profile, "" for a signed-out one
	Known   bool
	Stage   string
	Mail    MailReview
	Control struct {
		Element, Label                               string // whichever of them the task gave
		Acts, Submits, Secret, Harmless, Sure, Saves bool
	}
}

var (
	factFields = map[string][]string{
		"open": {"account", "known"}, "read": {"account", "known"},
		"click": {"account", "known", "control"}, "fill": {"account", "known", "control"},
		"sign_in": {"account", "stage"}, "mail_send": {"account", "mail"},
	}
	controlFields = []string{"element", "label", "acts", "submits", "secret", "harmless", "sure", "saves"}
	mailFields    = []string{"from", "to", "cc", "bcc", "subject", "body"}
)

// parseFacts takes only the fields of the operation, and all of them.
func parseFacts(reason string) (f facts, ok bool) {
	data, ok := strings.CutPrefix(reason, factsPrefix)
	if !ok || len(reason) > maxFacts {
		return f, false
	}
	var fields map[string]json.RawMessage
	if json.Unmarshal([]byte(data), &fields) != nil || json.Unmarshal([]byte(data), &f) != nil {
		return f, false
	}
	want, known := factFields[f.Op]
	if !known || !exactly(fields, append([]string{"op", "origin"}, want...)) {
		return f, false
	}
	nested := func(raw json.RawMessage, want []string) bool {
		var fields map[string]json.RawMessage
		return json.Unmarshal(raw, &fields) == nil && exactly(fields, want)
	}
	switch f.Op {
	case "click", "fill":
		return f, nested(fields["control"], controlFields) && f.Control.Element != "" && f.Control.Label != ""
	case "sign_in":
		return f, slices.Contains([]string{"ask", "done", "again"}, f.Stage)
	case "mail_send":
		return f, nested(fields["mail"], mailFields) && f.Mail.valid()
	}
	return f, true
}

// exactly reports whether an object has the wanted fields and no other. A
// null would leave a field at its zero value.
func exactly(fields map[string]json.RawMessage, want []string) bool {
	if len(fields) != len(want) {
		return false
	}
	for _, name := range want {
		if raw, ok := fields[name]; !ok || string(raw) == "null" {
			return false
		}
	}
	return true
}

// takeFacts checks the plugin's facts against the browser call they are about
// and puts them on the ask. An ask it refuses must not be shown.
func (a *Ask) takeFacts(reason string) bool {
	f, ok := parseFacts(reason)
	args, u := a.browserTarget()
	site, public := trust.SiteOf(f.Origin)
	if !ok || u == nil || site != f.Origin {
		return false
	}
	// While the user signs in, the window can be on another site.
	own, _ := trust.SiteOf(u.String())
	if own != site && (f.Op != "sign_in" || f.Stage == "ask") {
		return false
	}
	action, chrome := args["action"], strings.HasPrefix(f.Account, chromePrefix)
	if action == "sign_in" && chrome {
		action = "open" // the user is signed in there already, or is asked to once it is open
	}
	switch f.Op {
	case "read": // an open asks for the read of its page in the same step
		ok = action == "read" || action == "open"
	case "mail_send":
		ok = action == "click"
	case "sign_in":
		ok = action == f.Op || chrome && action == "open" && f.Stage != "again"
	default:
		ok = action == f.Op
	}
	if !ok || f.Op == "sign_in" && !chrome && (u.Scheme != "https" || u.RawQuery != "") {
		return false
	}
	a.Op, a.Origin, a.Account, a.Control, a.Stage = f.Op, f.Origin, f.Account, f.Control.Label, f.Stage
	a.Facts = trust.Facts{
		Verified: a.Matched, Place: trust.Place{Key: site, Account: f.Account}, Whole: public,
		// Where the user signed in in Voxt's own window it asks once, also for a site that they name.
		Reads: (f.Op == "open" || f.Op == "read") && (f.Account == "" || chrome), Clear: true, Known: f.Known,
	}
	a.Facts.Line = sensitivePage(u)
	step := []string{f.Op, site, f.Account, u.String()}
	switch f.Op {
	case "click", "fill":
		c := f.Control
		a.Facts.Clear = c.Harmless && (f.Account == "" || c.Sure)
		if f.Op == "fill" && f.Account != "" && c.Saves {
			// Typing is all that it does, and the user allows that for the page.
			a.Facts.Clear, a.Facts.Page = true, trust.Place{Key: site + cmp.Or(u.EscapedPath(), "/"), Account: f.Account}
		}
		a.Facts.Line = a.Facts.Line || c.Acts || c.Submits || c.Secret
		step = append(step, c.Element, c.Label, args["value"])
	case "sign_in":
		// Refusing the site signed out says nothing about signing in to it.
		a.Facts.Line, a.Facts.Place = true, trust.Place{Key: own, Account: "sign-in"}
		step = []string{f.Op, own}
	case "mail_send":
		a.Facts.Line, a.Mail = true, &f.Mail
		step = append(step, f.Mail.To, f.Mail.CC, f.Mail.BCC, f.Mail.Subject, f.Mail.Body)
	}
	a.Facts.Step = strings.Join(step, "\x00")
	return true
}

// "auth" also starts "author", which is no sign-in page.
var sensitive = regexp.MustCompile(`(?i)(?:accounts?\.|log[-_]?(?:in|out|off)|sign[-_]?(?:in|up|out|off)|delete|unsubscribe|auth(?:$|[^o]|ori)|password|passkey|verify|verification|security|checkout|payment|billing|token|secret|oauth|two.factor|/mfa|/otp)`)

// sensitivePage reports whether an address looks like one for signing in,
// paying or the safety of an account. Every step there asks, also at a site
// that the user named or allowed.
func sensitivePage(u *url.URL) bool {
	query, err := url.QueryUnescape(u.RawQuery)
	return err != nil || sensitive.MatchString(u.Host+u.Path) || sensitive.MatchString(query) || sensitive.MatchString(u.Fragment)
}

// takeApp is the same for the Mac app tool, whose reasons name no facts. Only
// reading Mail can be granted for longer than the step.
func (a *Ask) takeApp(reason string) bool {
	const appPrompt = "voxt-session:Allow computer use to launch if needed, read, capture, and control "
	args := stringArgs(a.Step.Input, "app", "action", "element", "value", "description")
	if reason == "voxt-mail-read" && args["app"] == "com.apple.mail" && args["action"] == "read" {
		a.MailRead, reason = true, "voxt-action"
	}
	if args == nil || reason != "voxt-action" && !strings.HasPrefix(reason, appPrompt) {
		return false
	}
	a.Op, a.ComputerConsent = "app", strings.TrimPrefix(reason, "voxt-session:")
	a.Facts = trust.Facts{
		Verified: a.Matched, Place: trust.Place{Key: args["app"]}, Line: !a.MailRead, Whole: a.MailRead, Clear: true, Known: true,
		Step: strings.Join([]string{"app", args["app"], args["action"], args["element"], args["value"], a.ComputerConsent}, "\x00"),
	}
	return true
}

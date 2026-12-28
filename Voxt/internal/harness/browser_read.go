package harness

import (
	"encoding/json"
	"net/url"
	"regexp"
	"slices"
	"strings"
)

const (
	browserReadPrefix = "voxt-browser-read:"
	browserActPrefix  = "voxt-browser-act:"  // a click or a text that changes and sends nothing, by the model and by the plugin
	browserLinkPrefix = "voxt-browser-link:" // the open address is a link on a page of that origin the user let the task read
)

// Parse the actual call without trusting descriptions, extra keys or duplicate fields.
func (a *Ask) browserTarget() (string, *url.URL) {
	if !json.Valid([]byte(a.Step.Input)) {
		return "", nil
	}
	d := json.NewDecoder(strings.NewReader(a.Step.Input))
	if token, _ := d.Token(); token != json.Delim('{') {
		return "", nil
	}
	fields := map[string]string{}
	for d.More() {
		key, _ := d.Token()
		k, ok := key.(string)
		if !ok || !slices.Contains([]string{"action", "url", "part", "description", "element", "label", "value", "changes"}, k) {
			return "", nil
		}
		if _, dup := fields[k]; dup {
			return "", nil
		}
		value, _ := d.Token()
		s, ok := value.(string)
		if !ok {
			return "", nil
		}
		fields[k] = s
	}
	action := fields["action"]
	control := action == "click" || action == "fill"
	if _, ok := fields["element"]; ok != control {
		return "", nil
	}
	for _, k := range []string{"label", "value", "changes"} {
		if _, ok := fields[k]; ok && !control {
			return "", nil
		}
	}
	if action == "click" && fields["changes"] != "no" {
		return "", nil
	}
	raw := fields["url"]
	u, err := url.Parse(raw)
	if err != nil || u.User != nil || u.Hostname() == "" || (u.Scheme != "https" && u.Scheme != "http") || strings.ContainsAny(raw, "\\\r\n\t") {
		return "", nil
	}
	return action, u
}

// The plugin supplies the origin independently of the tool input.
func (a *Ask) browserRead(origin string) bool {
	// An open asks for the read of its page in the same step.
	action, u := a.browserTarget()
	if action != "read" && action != "open" {
		return false
	}
	if origin != browserOrigin(u) {
		return false
	}
	a.BrowserRead = true
	// A valid read can still require a separate one-time decision.
	if a.Matched && readableBrowserURL(*u) {
		a.BrowserOrigin = origin
	}
	return true
}

// browserOrigin is u's origin as a browser writes it.
func browserOrigin(u *url.URL) string {
	host := strings.ToLower(u.Host)
	if u.Scheme == "https" && u.Port() == "443" || u.Scheme == "http" && u.Port() == "80" {
		host = strings.TrimSuffix(host, ":"+u.Port())
	}
	return u.Scheme + "://" + host
}

// browserAct is a click or a text on a page that the site's choice can cover.
func (a *Ask) browserAct(origin string) bool {
	action, u := a.browserTarget()
	if (action != "click" && action != "fill") || origin != browserOrigin(u) {
		return false
	}
	if a.Matched && readableBrowserURL(*u) {
		a.BrowserAct = origin
	}
	return true
}

// "auth" also starts "author", which is no sign-in page.
var sensitiveBrowserPage = regexp.MustCompile(`(?i)(?:accounts?\.|log[-_]?(?:in|out|off)|sign[-_]?(?:in|up|out|off)|delete|unsubscribe|auth(?:$|[^o]|ori)|password|passkey|verify|verification|security|checkout|payment|billing|token|secret|oauth|two.factor|/mfa|/otp)`)
var mailboxFragment = regexp.MustCompile(`^inbox(?:/[a-zA-Z0-9_-]+)?$`)

// readableBrowserURL also takes a query: the user let the task open that page, or read one that links to it.
func readableBrowserURL(u url.URL) bool {
	if len(u.RawQuery) > 256 || sensitiveBrowserPage.MatchString(u.RawQuery) {
		return false
	}
	u.RawQuery = ""
	// A fragment stays in the browser. In a mailbox it can hold the user's words.
	if !mailboxHost(u.Hostname()) && len(u.Fragment) <= 256 && !sensitiveBrowserPage.MatchString(u.Fragment) {
		u.Fragment, u.RawFragment = "", ""
	}
	return reusableBrowserURL(u)
}

func reusableBrowserURL(u url.URL) bool {
	if u.Scheme != "https" || u.RawPath != "" || strings.Contains(u.Path, "%") || sensitiveBrowserPage.MatchString(u.Host+u.Path) {
		return false
	}
	if mailboxHost(u.Hostname()) && mailboxFragment.MatchString(u.Fragment) {
		u.Fragment = ""
	}
	return plainBrowserURL(&u)
}

func mailboxHost(host string) bool {
	return slices.Contains([]string{"mail.google.com", "outlook.live.com", "outlook.office.com", "outlook.office365.com", "outlook.cloud.microsoft"}, strings.ToLower(host))
}

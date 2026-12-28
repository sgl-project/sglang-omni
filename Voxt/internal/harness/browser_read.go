package harness

import (
	"encoding/json"
	"net/url"
	"regexp"
	"strings"
)

const (
	browserReadPrefix = "voxt-browser-read:"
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
		if !ok || (k != "action" && k != "url" && k != "part" && k != "description") {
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
	raw := fields["url"]
	u, err := url.Parse(raw)
	if err != nil || u.User != nil || u.Hostname() == "" || (u.Scheme != "https" && u.Scheme != "http") || strings.ContainsAny(raw, "\\\r\n\t") {
		return "", nil
	}
	return fields["action"], u
}

// The plugin supplies the origin independently of the tool input.
func (a *Ask) browserRead(origin string) bool {
	// An open asks for the read of its page in the same step.
	action, u := a.browserTarget()
	if action != "read" && action != "open" {
		return false
	}
	host := strings.ToLower(u.Host)
	if u.Scheme == "https" && u.Port() == "443" || u.Scheme == "http" && u.Port() == "80" {
		host = strings.TrimSuffix(host, ":"+u.Port())
	}
	if origin != u.Scheme+"://"+host {
		return false
	}
	a.BrowserRead = true
	// A valid read can still require a separate one-time decision.
	if a.Matched && readableBrowserURL(*u) {
		a.BrowserOrigin = origin
	}
	return true
}

// "auth" also starts "author", which is no sign-in page.
var sensitiveBrowserPage = regexp.MustCompile(`(?i)(?:accounts?\.|log[-_]?in|sign[-_]?in|sign[-_]?up|auth(?:$|[^o]|ori)|password|passkey|verify|verification|security|checkout|payment|billing|token|secret|oauth|two.factor|/mfa|/otp)`)
var mailboxFragment = regexp.MustCompile(`^inbox(?:/[a-zA-Z0-9_-]+)?$`)

// readableBrowserURL also takes a query: the user let the task open that page, or read one that links to it.
func readableBrowserURL(u url.URL) bool {
	if len(u.RawQuery) > 256 || sensitiveBrowserPage.MatchString(u.RawQuery) {
		return false
	}
	u.RawQuery = ""
	return reusableBrowserURL(u)
}

func reusableBrowserURL(u url.URL) bool {
	if u.Scheme != "https" || u.RawPath != "" || strings.Contains(u.Path, "%") || sensitiveBrowserPage.MatchString(u.Host+u.Path) {
		return false
	}
	switch u.Hostname() {
	case "mail.google.com", "outlook.live.com", "outlook.office.com", "outlook.office365.com":
		if mailboxFragment.MatchString(u.Fragment) {
			u.Fragment = ""
		}
	}
	return plainBrowserURL(&u)
}

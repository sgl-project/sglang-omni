package harness

import (
	"encoding/json"
	"net/url"
	"regexp"
	"strings"
)

const browserReadPrefix = "voxt-browser-read:"

// The plugin supplies the origin independently of the tool input. Require
// an exact read, never infer one from a label or the model's description.
func (a *Ask) browserRead(origin string) bool {
	if !json.Valid([]byte(a.Step.Input)) {
		return false
	}
	d := json.NewDecoder(strings.NewReader(a.Step.Input))
	if token, _ := d.Token(); token != json.Delim('{') {
		return false
	}
	fields := map[string]string{}
	for d.More() {
		key, _ := d.Token()
		k, ok := key.(string)
		if !ok || (k != "action" && k != "url" && k != "description") {
			return false
		}
		if _, dup := fields[k]; dup {
			return false
		}
		value, _ := d.Token()
		s, ok := value.(string)
		if !ok {
			return false
		}
		fields[k] = s
	}
	raw := fields["url"]
	u, err := url.Parse(raw)
	if err != nil || fields["action"] != "read" || u.User != nil || u.Hostname() == "" || (u.Scheme != "https" && u.Scheme != "http") || strings.ContainsAny(raw, "\\\r\n\t") {
		return false
	}
	host := strings.ToLower(u.Host)
	if u.Scheme == "https" && u.Port() == "443" || u.Scheme == "http" && u.Port() == "80" {
		host = strings.TrimSuffix(host, ":"+u.Port())
	}
	if origin != u.Scheme+"://"+host {
		return false
	}
	// A valid read can still require a separate one-time decision.
	if a.Matched && reusableBrowserURL(*u) {
		a.BrowserOrigin = origin
	}
	return true
}

var sensitiveBrowserPage = regexp.MustCompile(`(?i)(?:accounts?\.|log[-_]?in|sign[-_]?in|sign[-_]?up|auth|password|passkey|verify|verification|security|checkout|payment|billing|token|secret|oauth|two.factor|/mfa|/otp)`)
var mailboxFragment = regexp.MustCompile(`^inbox(?:/[a-zA-Z0-9_-]+)?$`)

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

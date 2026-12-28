package harness

import (
	"encoding/json"
	"net/url"
	"regexp"
	"strings"
)

// MailReview is a transient observation from the browser, never a model
// argument. It is only attached to a pending approval, not to saved steps.
type MailReview struct {
	From, To, CC, BCC, Subject, Body string
}

// Match the single bare sender address accepted by compose in browser-page.mjs.
var reviewSender = regexp.MustCompile(`^[a-zA-Z0-9_+%-]+(?:\.[a-zA-Z0-9_+%-]+)*@[a-zA-Z0-9](?:[a-zA-Z0-9-]*[a-zA-Z0-9])?(?:\.[a-zA-Z0-9](?:[a-zA-Z0-9-]*[a-zA-Z0-9])?)+$`)

func (a *Ask) browserReason(reason string) bool {
	if origin, ok := strings.CutPrefix(reason, browserReadPrefix); ok {
		return a.browserRead(origin)
	}
	if origin, ok := strings.CutPrefix(reason, browserLinkPrefix); ok {
		action, u := a.browserTarget()
		if action != "open" || origin != u.Scheme+"://"+strings.ToLower(u.Host) {
			return false
		}
		if a.Matched && readableBrowserURL(*u) && u.Fragment == "" {
			a.BrowserPage = u.String()
		}
		return true
	}
	if reason == "voxt-browser-action" {
		if action, u := a.browserTarget(); a.Matched && action == "open" && reusableBrowserURL(*u) && u.RawQuery == "" && u.Fragment == "" {
			a.BrowserPage = u.String()
		}
		return true
	}
	var op struct{ Action, URL string }
	if json.Unmarshal([]byte(a.Step.Input), &op) != nil {
		return false
	}
	switch reason {
	case "voxt-mail-login", "voxt-mail-resume":
		u, err := url.Parse(op.URL)
		if err != nil || op.Action != "read" || u.Scheme != "https" || u.User != nil {
			return false
		}
		switch u.Host {
		case "mail.google.com":
			a.MailProvider = "Gmail"
		case "outlook.live.com", "outlook.office.com", "outlook.office365.com":
			a.MailProvider = "Outlook"
		default:
			return false
		}
		a.MailResume = reason == "voxt-mail-resume"
		return true
	}
	const prefix = "voxt-mail-send:"
	if op.Action != "click" || !strings.HasPrefix(reason, prefix) || len(reason) > 65536 {
		return false
	}
	var mail MailReview
	if json.Unmarshal([]byte(reason[len(prefix):]), &mail) != nil || len(mail.From) > 254 || !reviewSender.MatchString(mail.From) ||
		strings.TrimSpace(mail.To) == "" || strings.TrimSpace(mail.Body) == "" || strings.ContainsAny(mail.To+mail.CC+mail.BCC+mail.Subject, "\r\n") {
		return false
	}
	a.Mail = &mail
	return true
}

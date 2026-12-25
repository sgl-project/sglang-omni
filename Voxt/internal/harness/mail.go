package harness

import (
	"encoding/json"
	"net/url"
	"strings"
)

// MailReview is a transient observation from the browser, never a model
// argument. It is only attached to a pending approval, not to saved steps.
type MailReview struct {
	To, CC, BCC, Subject, Body string
}

func (a *Ask) browserReason(reason string) bool {
	if origin, ok := strings.CutPrefix(reason, browserReadPrefix); ok {
		return a.browserRead(origin)
	}
	if reason == "voxt-browser-action" {
		return true
	}
	var op struct{ Action, URL string }
	if json.Unmarshal([]byte(a.Step.Input), &op) != nil {
		return false
	}
	switch reason {
	case "voxt-extension-action":
		u, err := url.Parse(op.URL)
		a.Extension = a.Matched && err == nil && u.Scheme == "https" && u.Hostname() != "" && u.User == nil && (op.Action == "open" || op.Action == "read")
		return a.Extension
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
	if json.Unmarshal([]byte(reason[len(prefix):]), &mail) != nil || strings.TrimSpace(mail.To) == "" || strings.TrimSpace(mail.Body) == "" || strings.ContainsAny(mail.To+mail.CC+mail.BCC+mail.Subject, "\r\n") {
		return false
	}
	a.Mail = &mail
	return true
}

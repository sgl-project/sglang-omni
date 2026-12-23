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

// Match the single bare sender address accepted by compose in browser.mjs.
var reviewSender = regexp.MustCompile(`^[a-zA-Z0-9_+%-]+(?:\.[a-zA-Z0-9_+%-]+)*@[a-zA-Z0-9](?:[a-zA-Z0-9-]*[a-zA-Z0-9])?(?:\.[a-zA-Z0-9](?:[a-zA-Z0-9-]*[a-zA-Z0-9])?)+$`)

func (a *Ask) browserReason(reason string) bool {
	if reason == "voxt-browser-action" {
		return true
	}
	var op struct{ Action, URL string }
	if json.Unmarshal([]byte(a.Step.Input), &op) != nil {
		return false
	}
	switch reason {
	case "voxt-browser-site":
		u, err := url.Parse(op.URL)
		if err != nil || op.Action != "open" || u.Scheme != "https" || u.User != nil || strings.ContainsAny(op.URL, " \t\r\n\\") {
			return false
		}
		a.SavedSite = map[string]string{"www.youtube.com": "YouTube", "youtube.com": "YouTube", "github.com": "GitHub", "x.com": "X", "www.linkedin.com": "LinkedIn", "linkedin.com": "LinkedIn"}[u.Host]
		return a.SavedSite != ""
	case "voxt-browser-personal":
		u, err := url.Parse(op.URL)
		a.PersonalOpen = op.Action == "open_personal" && err == nil && u.Scheme == "https" && u.Hostname() != "" && u.User == nil && !strings.ContainsAny(op.URL, " \t\r\n\\")
		return a.PersonalOpen
	case "voxt-browser-safari":
		a.SafariOpen = op.Action == "open"
		return a.SafariOpen
	case "voxt-browser-missing":
		a.BrowserMissing = op.Action == "open"
		return a.BrowserMissing
	case "voxt-mail-login":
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

package harness

import (
	"regexp"
	"strings"
)

// MailReview is a transient observation from the browser, never a model
// argument. It is only attached to a pending approval, not to saved steps.
type MailReview struct {
	From, To, CC, BCC, Subject, Body string
}

// Match the single bare sender address accepted by compose in browser-world.js.
var reviewSender = regexp.MustCompile(`^[a-zA-Z0-9_+%-]+(?:\.[a-zA-Z0-9_+%-]+)*@[a-zA-Z0-9](?:[a-zA-Z0-9-]*[a-zA-Z0-9])?(?:\.[a-zA-Z0-9](?:[a-zA-Z0-9-]*[a-zA-Z0-9])?)+$`)

func (m MailReview) valid() bool {
	return len(m.From) <= 254 && reviewSender.MatchString(m.From) && strings.TrimSpace(m.To) != "" && strings.TrimSpace(m.Body) != "" &&
		!strings.ContainsAny(m.To+m.CC+m.BCC+m.Subject, "\r\n")
}

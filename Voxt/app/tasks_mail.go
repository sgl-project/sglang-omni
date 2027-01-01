package main

import (
	"strings"
	"unicode"
)

// A draft is display text only. Never turn a name or a placeholder into an
// address. The original answer remains available in Give.
type taskMailDraft struct {
	From, To, CC, BCC, Subject, Body string
}

// Default Copy and Insert target the compose field. Never paste headers
// (particularly Bcc addresses) into the message body.
func (a taskAnswerViewState) pasteText() string {
	if a.Result != nil && a.Result.Mail != nil {
		return a.Result.Mail.Body
	}
	if a.Result != nil && a.Result.Kind == "summary" && a.Result.Summary != a.Give {
		return a.Result.Summary + "\n\n" + a.Result.Previews[0].URL
	}
	if a.inline != nil {
		return a.inline.plain
	}
	return a.Give
}

// Accept only a complete standalone draft. Before the body, unknown or
// repeated headers must fall back to plain text rather than disappear.
func parseTaskMail(text string) *taskMailDraft {
	var draft taskMailDraft
	rest := strings.ReplaceAll(text, "\r\n", "\n")
	for rest != "" {
		line, more, _ := strings.Cut(rest, "\n")
		if strings.TrimSpace(line) == "" {
			if draft.Subject == "" || draft.To == "" {
				return nil
			}
			rest = strings.TrimLeft(more, "\n")
			first, tail, _ := strings.Cut(rest, "\n")
			switch key, value := taskMailHeader(first); key {
			case "body", "正文":
				draft.Body = strings.TrimLeft(value+"\n"+tail, "\n")
			case "to", "收件人", "cc", "抄送", "bcc", "密送", "subject", "主题", "from", "发件人":
				return nil
			default:
				draft.Body = rest
			}
			break
		}
		key, value := taskMailHeader(line)
		var field *string
		switch key {
		case "to", "收件人":
			field = &draft.To
		case "cc", "抄送":
			field = &draft.CC
		case "bcc", "密送":
			field = &draft.BCC
		case "subject", "主题":
			field = &draft.Subject
		case "body", "正文":
			draft.Body = strings.TrimLeft(value+"\n"+more, "\n")
		default:
			return nil
		}
		if field == nil {
			break
		}
		if *field != "" || value == "" || strings.IndexFunc(value, func(r rune) bool { return unicode.IsControl(r) || unicode.Is(unicode.Cf, r) }) >= 0 {
			return nil
		}
		*field = value
		rest = more
	}
	draft.Body = strings.TrimSuffix(draft.Body, "\n")
	if draft.To == "" || draft.Subject == "" || strings.TrimSpace(draft.Body) == "" {
		return nil
	}
	// A second standalone draft must not be folded into the first card.
	var recipient bool
	for line := range strings.SplitSeq(draft.Body, "\n") {
		switch key, _ := taskMailHeader(line); key {
		case "to", "收件人":
			recipient = true
		case "cc", "bcc", "抄送", "密送":
			continue
		case "subject", "主题":
			if recipient {
				return nil
			}
		default:
			recipient = false
		}
	}
	return &draft
}

func taskMailHeader(line string) (string, string) {
	line = strings.TrimSpace(line)
	key, value, ok := strings.Cut(line, ":")
	if !ok || strings.Contains(key, "：") {
		key, value, ok = strings.Cut(line, "：")
	}
	if !ok {
		return "", ""
	}
	// Both **Subject**: and **Subject:** occur in Markdown replies.
	if strings.HasPrefix(key, "**") {
		key = strings.TrimPrefix(key, "**")
		if strings.HasSuffix(key, "**") {
			key = strings.TrimSuffix(key, "**")
		} else if strings.HasPrefix(value, "**") {
			value = strings.TrimPrefix(value, "**")
		} else {
			return "", ""
		}
	}
	return strings.ToLower(strings.TrimSpace(key)), strings.TrimSpace(value)
}

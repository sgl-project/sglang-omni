package main

import (
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"
)

type taskInlineReply struct {
	parts []taskInlinePart
	plain string
}

type taskInlinePart struct {
	text, url string
}

// Match labelled web links before bare addresses. Never reinterpret an image,
// escaped link, code sample or an unsafe destination as a clickable substring.
var taskInlinePattern = regexp.MustCompile(`!?\[([^\]\n]+)\]\((https?://(?:[^()\s]|\([^()\s]*\))+)\)|` + taskSummaryAddress.String())

// Address-like labels must show the exact destination, including the path.
var taskAddressLabel = regexp.MustCompile(`://|//|[\pL\pN_-][.。．｡]\pL|(?:[0-9]{1,3}\.){3}[0-9]{1,3}|(?i:^localhost(?:[:/]|$))`)
var taskBullet = regexp.MustCompile(`(?m)^([ \t]*)[-*] `)

// A fragment after a link starts mid-line. Only replace list markers at
// the start of a real line, never a dash separating two links.
func taskInlineText(text string, start int) taskInlinePart {
	offset := 0
	if start != 0 {
		offset = strings.IndexByte(text, '\n') + 1
		if offset == 0 {
			return taskInlinePart{text: text}
		}
	}
	return taskInlinePart{text: text[:offset] + taskBullet.ReplaceAllString(text[offset:], "${1}•  ")}
}

func taskInlineParts(text string, result *taskResult) *taskInlineReply {
	if len(text) > 16384 || !strings.Contains(text, "://") || strings.Count(text, "://") > 100 || strings.Contains(text, "```") {
		return nil
	}
	if result != nil {
		for _, p := range result.Previews {
			if p.VideoID != "" {
				return nil
			}
		}
		switch result.Kind {
		case "summary":
			if strings.HasSuffix(text, "\n"+result.Previews[0].URL) {
				return nil
			}
		case "link":
			// Preserve explicit source cards and video controls.
			if !strings.Contains(text, "](") {
				return nil
			}
		default:
			return nil
		}
	}
	var parts []taskInlinePart
	var plain strings.Builder
	last := 0
	for _, m := range taskInlinePattern.FindAllStringSubmatchIndex(text, -1) {
		start, end := m[0], m[1]
		before := text[:start]
		if strings.Count(before, "`")%2 != 0 || strings.HasSuffix(before, "\\") {
			continue
		}
		raw := text[start:end]
		label := ""
		if m[2] >= 0 {
			if raw[0] == '!' {
				continue
			}
			label, raw = text[m[2]:m[3]], text[m[4]:m[5]]
			if strings.TrimSpace(label) == "" || strings.ContainsAny(label, "[`") || strings.IndexFunc(label, func(r rune) bool { return unicode.IsControl(r) || unicode.Is(unicode.Cf, r) }) >= 0 {
				continue
			}
			if taskAddressLabel.MatchString(strings.TrimSpace(label)) {
				label = raw
			}
		} else {
			if r, _ := utf8.DecodeLastRuneInString(before); start > 0 && !unicode.IsSpace(r) && !strings.ContainsRune("：:", r) {
				continue
			}
			raw = strings.TrimRight(raw, ".,;:!?")
			if strings.ContainsAny(raw, "()[]\"") {
				continue
			}
			end = start + len(raw)
			label = raw
		}
		if taskSourceURL(raw) == nil {
			continue
		}
		if last < start {
			parts = append(parts, taskInlineText(text[last:start], last))
		}
		plain.WriteString(text[last:start])
		if label == raw {
			plain.WriteString(raw)
		} else {
			plain.WriteString(label + " (" + raw + ")")
		}
		parts = append(parts, taskInlinePart{text: label, url: raw})
		last = end
	}
	if last == 0 {
		return nil
	}
	if last < len(text) {
		parts = append(parts, taskInlineText(text[last:], last))
	}
	plain.WriteString(text[last:])
	return &taskInlineReply{parts, plain.String()}
}

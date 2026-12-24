package main

import (
	"regexp"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"
)

// A single source can accompany a longer answer. Keep its original position
// for inline plain URLs. For Markdown, retain the label in the sentence and
// keep the destination on the preview for the separate Copy link action.
var taskSummaryAddress = regexp.MustCompile(`https?://[^\s，。；！？、（）【】《》“”‘’]+`)

func taskSummarySource(text string) *taskResult {
	if strings.Count(text, "://") != 1 || strings.ContainsAny(text, "\x60\t\\") {
		return nil
	}
	at := taskSummaryAddress.FindStringIndex(text)
	if at == nil {
		return nil
	}
	before, raw, after := text[:at[0]], text[at[0]:at[1]], text[at[1]:]
	body, title := text, ""
	if strings.HasSuffix(before, "](") {
		end := strings.TrimRight(raw, ".,;:!?")
		after = raw[len(end):] + after
		raw = end
		i := strings.LastIndex(before, "[")
		if i < 0 || i >= len(before)-2 || !strings.HasSuffix(raw, ")") {
			return nil
		}
		title = before[i+1 : len(before)-2]
		if strings.ContainsAny(title, "[]\n") {
			return nil
		}
		raw = strings.TrimSuffix(raw, ")")
		if taskAddressLabel.MatchString(strings.TrimSpace(title)) {
			// Let the inline renderer substitute the actual destination once.
			return nil
		}
		body = strings.TrimSpace(before[:i] + title + after)
	} else {
		if r, _ := utf8.DecodeLastRuneInString(before); before != "" && !unicode.IsSpace(r) && !strings.ContainsRune("：:", r) {
			return nil
		}
		raw = strings.TrimRight(raw, ".,;:!?")
		if after == "" && strings.HasSuffix(text, raw) && strings.HasSuffix(strings.TrimRight(before, " "), "\n") {
			body = strings.TrimSpace(before)
		}
	}
	if strings.ContainsAny(raw, "()[]\"") || strings.TrimSpace(before+after) == "" || body == "" {
		return nil
	}
	u := taskSourceURL(raw)
	if u == nil {
		return nil
	}
	return &taskResult{Kind: "summary", Summary: body, Previews: []*taskSourcePreview{taskPreview(u, raw, title, "")}}
}

// Copy only answer content. The separate Copy link action owns preview URLs.
func (a taskAnswerViewState) copyText() string {
	if a.Result == nil && strings.HasPrefix(a.Give, "|") {
		if a.dev == nil {
			a.developer(a.Give, "", "")
		}
		if a.dev != nil && a.dev.kind == "table" {
			return taskTableText(a.dev.table)
		}
	}
	if a.Result != nil && a.Result.Kind == "summary" {
		return a.Result.Summary
	}
	return a.pasteText()
}

// copyTaskAnswer copies what a task's answer gives.
func (a *app) copyTaskAnswer(id string) {
	item := a.task(id)
	if item == nil {
		return
	}
	if text := item.currentAnswer().copyText(); text != "" {
		a.copyFeatureText(text)
		a.tasksUI.copied = id
		a.later(1500*time.Millisecond, func() {
			if a.tasksUI.copied == id {
				a.tasksUI.copied = ""
				a.syncTaskPanel()
			}
		})
	}
}

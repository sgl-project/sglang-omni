package main

import (
	"strings"
	"unicode"
	"unicode/utf8"
)

// A result is already useful as plain text on older clients and the clipboard.
// Only enhance complete replies. Never drop unrecognized lines or invent fields.
type taskResult struct {
	edit     *taskMailEdit
	Kind     string
	Summary  string
	Mail     *taskMailDraft
	Items    []taskResultItem
	Previews []*taskSourcePreview
}

type taskResultItem struct {
	Symbol, Title, Value, Extra string
	Detail, Source              string
}

func parseTaskResult(text string) *taskResult {
	if len(text) > 16384 || strings.Contains(text, "```") {
		return nil
	}
	if mail := parseTaskMail(text); mail != nil {
		return &taskResult{Kind: "mail", Mail: mail}
	}
	symbol, _, ok := strings.Cut(text, " ")
	kind := resultKind(symbol)
	links := strings.Count(text, "://")
	if links > 100 {
		return nil
	}
	if !ok || kind == "" {
		if links >= 2 {
			return taskSourceList(text)
		}
		if one := singleTaskSource(text); one != nil {
			return one
		}
		return taskSummarySource(text)
	}
	// Keep other multi-source answers (logs, status reports, etc.) intact.
	if links > 1 && kind != "search" {
		return nil
	}
	result := &taskResult{Kind: kind}
	for line := range strings.SplitSeq(text, "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		if strings.IndexFunc(line, func(r rune) bool { return unicode.IsControl(r) || unicode.Is(unicode.Cf, r) }) >= 0 {
			return nil
		}
		mark, body, _ := strings.Cut(line, " ")
		if kind := resultKind(mark); kind != "" {
			if kind != result.Kind || kind != "search" && len(result.Items) >= 5 || body == "" {
				return nil
			}
			title, value, _ := strings.Cut(body, " · ")
			value, extra, _ := strings.Cut(value, " · ")
			item := taskResultItem{Symbol: mark, Title: strings.TrimSpace(title), Value: strings.TrimSpace(value), Extra: strings.TrimSpace(extra)}
			if !item.valid(kind) {
				return nil
			}
			result.Items = append(result.Items, item)
			continue
		}
		if len(result.Items) == 0 {
			return nil
		}
		item := &result.Items[len(result.Items)-1]
		if item.Source != "" {
			return nil
		}
		if strings.Contains(line, "://") {
			if taskSourceURL(line) == nil {
				return nil
			}
			item.Source = line
		} else if item.Detail == "" {
			item.Detail = line
		} else {
			return nil
		}
	}
	if result.Kind == "search" {
		if links != len(result.Items) {
			return nil
		}
		for _, item := range result.Items {
			u := taskSourceURL(item.Source)
			if u == nil {
				return nil
			}
			result.Previews = append(result.Previews, taskPreview(u, item.Source, item.Title, item.Detail))
		}
	}
	return result
}

func resultKind(mark string) string {
	switch strings.TrimSuffix(mark, "\ufe0f") {
	case "☀", "🌤", "⛅", "☁", "🌧", "🌦", "⛈", "🌨", "❄", "🌫", "🌙":
		return "weather"
	case "📍":
		return "place"
	case "🧮":
		return "number"
	case "🔎":
		return "search"
	case "✅", "❌", "⏳":
		return "check"
	case "📅":
		return "event"
	}
	return ""
}

func (item taskResultItem) valid(kind string) bool {
	if item.Title == "" || utf8.RuneCountInString(item.Title) > 100 || strings.Contains(item.Title+item.Value+item.Extra, "://") {
		return false
	}
	if kind == "search" {
		return item.Value == "" && item.Extra == ""
	}
	if item.Value == "" || utf8.RuneCountInString(item.Value) > 48 {
		return false
	}
	switch kind {
	case "weather":
		return strings.Contains(item.Value, "°") && strings.IndexFunc(item.Value, unicode.IsDigit) >= 0 && item.Extra != ""
	case "number", "place":
		return strings.IndexFunc(item.Value, unicode.IsDigit) >= 0
	}
	return true
}

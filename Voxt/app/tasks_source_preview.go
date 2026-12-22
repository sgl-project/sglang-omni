package main

import (
	"net/url"
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Build the preview from the returned text. Opening a task, including a
// saved one, must never contact a link or send its query to a preview service.
type taskSourcePreview struct {
	Host, Path, Reference, Title, Summary, URL string
}

func taskSourceURL(raw string) *url.URL {
	if strings.ContainsAny(raw, "\\<>") || strings.IndexFunc(raw, func(r rune) bool { return unicode.IsSpace(r) || unicode.IsControl(r) || unicode.Is(unicode.Cf, r) }) >= 0 {
		return nil
	}
	u, err := url.Parse(raw)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Hostname() == "" || u.User != nil {
		return nil
	}
	return u
}

var taskGitHubPath = regexp.MustCompile(`^/([a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+)/(pull|issues|actions/runs)/([0-9]+)(?:/|$)`)
var taskMarkdownURL = regexp.MustCompile(`^\[([^\]\n]+)\]\((https?://[^\s]+)\)$`)

func taskPreview(u *url.URL, raw, title, summary string) *taskSourcePreview {
	p := &taskSourcePreview{Host: u.Host, Path: u.EscapedPath(), Title: title, Summary: summary, URL: raw}
	if strings.EqualFold(u.Host, "github.com") {
		if m := taskGitHubPath.FindStringSubmatch(p.Path); m != nil {
			p.Path = m[1]
			switch m[2] {
			case "pull":
				p.Reference = "PR #" + m[3]
			case "issues":
				p.Reference = "Issue #" + m[3]
			case "actions/runs":
				p.Reference = "Actions #" + m[3]
			}
		}
	}
	if p.Title == "" {
		p.Title, p.Path = strings.TrimPrefix(p.Path, "/"), ""
		if p.Title == "" || p.Title == "/" {
			p.Title = raw
		}
	}
	return p
}

// Only recognize a complete address or a short caption with a standalone
// address. A paragraph with inline citations stays selectable as written.
func singleTaskSource(text string) *taskResult {
	if strings.Count(text, "://") != 1 {
		return nil
	}
	title, summary, raw := "", "", text
	if m := taskMarkdownURL.FindStringSubmatch(text); m != nil {
		title, raw = m[1], m[2]
	} else if before, after, ok := strings.Cut(text, "\n"); ok {
		title, raw = before, strings.TrimSpace(after)
		if line, rest, ok := strings.Cut(raw, "\n"); ok {
			summary, raw = line, strings.TrimSpace(rest)
		}
	}
	if strings.IndexFunc(title+summary, func(r rune) bool { return unicode.IsControl(r) || unicode.Is(unicode.Cf, r) }) >= 0 {
		return nil
	}
	if utf8.RuneCountInString(title) > 100 || utf8.RuneCountInString(summary) > 240 || strings.ContainsAny(title+summary, "`") {
		return nil
	}
	u := taskSourceURL(raw)
	if u == nil {
		return nil
	}
	return &taskResult{Kind: "link", Previews: []*taskSourcePreview{taskPreview(u, raw, title, summary)}}
}

// Two standalone links are often a PR and its checks. Longer lists require
// explicit search results, so a log or a list of references stays plain.
func taskSourcePair(text string) *taskResult {
	first, second, ok := strings.Cut(text, "\n")
	if !ok {
		return nil
	}
	second = strings.TrimSpace(second)
	if strings.Contains(second, "\n") {
		return nil
	}
	a, b := singleTaskSource(strings.TrimSpace(first)), singleTaskSource(second)
	if a == nil || b == nil || a.Previews[0].URL == b.Previews[0].URL {
		return nil
	}
	a.Previews = append(a.Previews, b.Previews[0])
	return a
}

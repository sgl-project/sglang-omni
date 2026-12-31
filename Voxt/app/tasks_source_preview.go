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
	status                                     []string
	Host, Path, Reference, Title, Summary, URL string
	VideoID                                    string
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

var taskVideoIDPattern = regexp.MustCompile(`^[a-zA-Z0-9_-]{11}$`)

// A thumbnail request must be derived from exactly one unambiguous video ID.
// Keep the original URL for opening and copying, including its time offset.
func taskYouTubeID(u *url.URL) string {
	if u == nil || (u.Scheme != "https" && u.Scheme != "http") || u.User != nil || u.RawPath != "" {
		return ""
	}
	q, err := url.ParseQuery(u.RawQuery)
	if err != nil {
		return ""
	}
	var id string
	switch strings.ToLower(u.Host) {
	case "www.youtube.com", "youtube.com", "m.youtube.com":
		switch {
		case u.Path == "/watch" && len(q["v"]) == 1:
			id = q.Get("v")
		case strings.HasPrefix(u.Path, "/shorts/") && !q.Has("v"):
			id = strings.TrimPrefix(u.Path, "/shorts/")
		case strings.HasPrefix(u.Path, "/embed/") && !q.Has("v"):
			id = strings.TrimPrefix(u.Path, "/embed/")
		}
	case "youtu.be":
		if !q.Has("v") && strings.HasPrefix(u.Path, "/") {
			id = u.Path[1:]
		}
	}
	if !taskVideoIDPattern.MatchString(id) {
		return ""
	}
	return id
}

var taskGitHubPath = regexp.MustCompile(`^/([a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+)/(pull|issues|actions/runs)/([0-9]+)(?:/|$)`)
var taskMarkdownURL = regexp.MustCompile(`^\[([^\]\n]+)\]\((https?://[^\s]+)\)$`)

func taskPreview(u *url.URL, raw, title, summary string) *taskSourcePreview {
	p := &taskSourcePreview{Host: u.Host, Path: u.EscapedPath(), Title: title, Summary: summary, URL: raw}
	if id := taskVideoID(u); id != "" {
		p.VideoID = id
		p.Path = ""
		if p.Title == "" {
			p.Title = id
		}
		return p
	}
	if strings.EqualFold(u.Host, "github.com") {
		if m := taskGitHubPath.FindStringSubmatch(p.Path); m != nil {
			p.Path = "/" + m[1]
			if strings.HasPrefix(summary, "CI ") && strings.Contains(summary, " · ") {
				p.status = strings.Split(summary, " · ")
			}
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
		if taskAddressLabel.MatchString(strings.TrimSpace(title)) {
			title = raw
		}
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

// Only convert complete lists. Leave a mixed paragraph, a log or a partial
// list intact so that surrounding explanations remain visible.
var taskListPrefix = regexp.MustCompile(`^(?:[-*•]|[0-9]+[.)、])\s+`)
var taskListAddress = regexp.MustCompile(`^(.+?) (?:— |– |- )(https?://\S+)$`)

func taskSourceList(text string) *taskResult {
	r := &taskResult{Kind: "link"}
	for line := range strings.SplitSeq(text, "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		line = taskListPrefix.ReplaceAllString(line, "")
		if m := taskListAddress.FindStringSubmatch(line); m != nil && !strings.Contains(m[1], "`") {
			line = m[1] + "\n" + m[2]
		}
		one := singleTaskSource(line)
		if one == nil {
			return nil
		}
		r.Previews = append(r.Previews, one.Previews[0])
	}
	if len(r.Previews) < 2 || len(r.Previews) == 2 && r.Previews[0].URL == r.Previews[1].URL {
		return nil
	}
	return r
}

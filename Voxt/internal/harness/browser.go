package harness

import (
	"encoding/json"
	"net/url"
	"regexp"
	"strings"
)

// Recognize direct requests, not a URL quoted in text to summarize or draft.
var browserOpenRequest = regexp.MustCompile(`(?i)^(?:请|帮我|请帮我|麻烦)?(?:在后台|后台)?(?:打开|播放|访问|浏览)\s*|^(?i:(?:please +)?(?:open|play|visit|browse) +)`)

// Only public-looking host names and plain URLs qualify for the shortcut.
// Never resolve a host just to decide whether to ask. Keep query strings,
// fragments and nonstandard ports behind approval, except a public video ID.
var publicBrowserHost = regexp.MustCompile(`^(?:[a-z0-9][a-z0-9-]*\.)+[a-z]{2,63}$`)
var publicVideoQuery = regexp.MustCompile(`^v=[a-zA-Z0-9_-]{11}$`)

func plainBrowserURL(u *url.URL) bool {
	h := strings.ToLower(u.Hostname())
	if !publicBrowserHost.MatchString(h) || u.Host != u.Hostname() || u.Fragment != "" || u.ForceQuery {
		return false
	}
	for _, suffix := range []string{".local", ".internal", ".localhost", ".lan", ".home", ".home.arpa", ".corp"} {
		if strings.HasSuffix(h, suffix) {
			return false
		}
	}
	// Account actions and shared secrets can also be encoded in the path.
	for _, segment := range strings.Split(strings.ToLower(u.Path), "/") {
		switch segment {
		case "reset", "reset-password", "password-reset", "verify", "magic-link", "invite", "oauth", "token", "login", "signin", "authorize":
			return false
		}
	}
	return u.RawQuery == "" || ((h == "www.youtube.com" || h == "youtube.com" || h == "m.youtube.com") && u.Path == "/watch" && publicVideoQuery.MatchString(u.RawQuery))
}

// Only use the latest user message. Background text, selections, previous
// turns and links returned by a tool do not grant access.
func requestedBrowserOpen(now Snapshot, step Step) bool {
	if now.State != Working || now.ID == "" || step.sessionID != now.ID || len(now.Words) == 0 || len(now.Asks) != 0 {
		return false
	}
	var args map[string]json.RawMessage
	var action, raw string
	if json.Unmarshal([]byte(step.Input), &args) != nil || json.Unmarshal(args["action"], &action) != nil || action != "open" || json.Unmarshal(args["url"], &raw) != nil {
		return false
	}
	u, err := url.Parse(raw)
	if err != nil || u.Scheme != "https" || u.Hostname() == "" || u.User != nil || !plainBrowserURL(u) || strings.Contains(raw, `\`) {
		return false
	}
	for _, prior := range now.Steps {
		if prior.Tool == "voxt_browser" && prior.Denied {
			return false
		}
	}
	// Match a full token, never a prefix, a nested redirect parameter or a
	// host with a different path, query or fragment.
	words := strings.TrimSpace(now.Words[len(now.Words)-1])
	loc := browserOpenRequest.FindStringIndex(words)
	if loc == nil {
		return false
	}
	rest := strings.TrimSpace(words[loc[1]:])
	if i := strings.IndexAny(rest, " \t\r\n，。！？、；"); i >= 0 {
		rest = rest[:i]
	}
	return rest == raw
}

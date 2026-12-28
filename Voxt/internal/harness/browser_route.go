package harness

import (
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

// Only a direct instruction in the user's own words selects an app.
// A mention in a page, URL, selected text or earlier turn is not consent.
// A word boundary also matches Chrome.md and Safari.py. Keep adjacent
// Chinese text and sentence punctuation, but leave file paths to the SDK.
const (
	browserEnd    = `(?:$|[\s\p{Han},?!:;，。！？：；]|\.(?:\s|$))`
	browserAction = `(?:please\s+)?(?:check|open|read|summarize|count|visit|browse)\s+[^\n]+\s+(?:in|using|with)\s+`
	personalName  = `(?:my|personal|signed[- ]in|current)\s+chrome`
)

var (
	namedBrowser   = regexp.MustCompile(`(?i)^(?:(?:请|帮我|请帮我|麻烦)?\s*(?:用|使用|在|通过)|(?:please\s+)?(?:use|using|in|with|open in)\s+)\s*(safari|firefox|chrome)` + browserEnd)
	browserSuffix  = regexp.MustCompile(`(?i)^` + browserAction + `(safari|firefox|chrome)[.!?]?$`)
	personalChrome = regexp.MustCompile(`(?i)^(?:(?:请|帮我|请帮我)?\s*(?:用|使用|在|通过|打开|查看)\s*(?:我的|个人|已登录的|当前的?)\s*chrome|(?:please\s+)?(?:use|using|in|with|open|check|read)\s+` + personalName + `)` + browserEnd + `|^` + browserAction + personalName + `[.!?]?$`)
	// Keep the small tool set for standalone inbox shortcuts. Any extra
	// subject (e.g. "Gmail API") stays with the SDK.
	mailboxRequest = regexp.MustCompile(`(?i)^(?:(?:请|帮我|请帮我)?\s*(?:查|查看|查一下|看看|打开|读取)\s*|(?:please\s+)?(?:check|read|open|summarize|count)\s+(?:my\s+)?)(?:gmail|outlook)(?:\s+inbox|\s*收件箱)?[.?!。？！]?$`)
	// "在 Chrome 扩展里加一个按钮" is about code, not about a browser to use.
	browserExtension = regexp.MustCompile(`(?i)^(?:请|帮我|请帮我|麻烦|please\s+)?\s*(?:在|in)\s*(?:the\s+|a\s+)?(?:safari|firefox|chrome)\s*(?:扩展|插件|extension|plugin|add-on)`)
	webTask          = regexp.MustCompile(`(?i)^(?:please |请|帮我|请帮我)?(?:open |visit |browse |打开|访问|浏览)\s*https?://|^use voxt_browser to open `)
	browserURL       = regexp.MustCompile(`(?i)https?://[^\s，。！？、；]+`)
)

// Only an explicit app chooses Safari or Firefox. A direct link can
// use the extension but does not itself require computer control.
func browserRequest(words string) (app string, personal, direct bool) {
	for _, pattern := range []*regexp.Regexp{namedBrowser, browserSuffix} {
		if match := pattern.FindStringSubmatch(words); match != nil && !browserExtension.MatchString(words) {
			app = strings.ToLower(match[1])
			break
		}
	}
	return app, personalChrome.MatchString(words), webTask.MatchString(words)
}

// BrowserProblem runs before submitting a draft. This is a capability
// hint only. Dispatch still checks the bridge and requests approval.
func BrowserProblem(words string, enabled, extension bool) string {
	words = strings.TrimSpace(words)
	app, personal, direct := browserRequest(words)
	// Standalone inbox requests use the same browser-only route as links.
	if app == "" && !personal && !(enabled && extension && (direct || mailboxRequest.MatchString(words))) {
		return ""
	}
	if !enabled {
		return "disabled"
	}
	if app == "safari" || app == "firefox" {
		return ""
	}
	if !extension {
		if personal {
			return "isolated"
		}
		return ""
	}
	// Validate the direct destination, never classify verbs such as
	// "send" in "do not send". The extension enforces its action schema.
	if link := browserURL.FindString(words); link != "" || direct {
		u, err := url.Parse(link)
		if err != nil || len(link) > 2048 || strings.Contains(link, `\`) ||
			u.Scheme != "https" || u.Hostname() == "" || u.User != nil || u.Port() != "" ||
			u.ForceQuery || u.RawQuery != "" || u.Fragment != "" && u.Fragment != "inbox" {
			return "readonly"
		}
	}
	home, err := os.UserHomeDir()
	if err != nil || !bridgePresent(home) {
		return "missing"
	}
	return ""
}

func bridgePresent(home string) bool {
	home, err := filepath.EvalSymlinks(home)
	if err != nil {
		return false
	}
	dir := filepath.Join(home, "Library", "Application Support", "Voxt", "ChromeBridge")
	if real, err := filepath.EvalSymlinks(dir); err != nil || real != dir {
		return false
	}
	for path, kind := range map[string]os.FileMode{dir: os.ModeDir, filepath.Join(dir, "bridge.sock"): os.ModeSocket} {
		info, err := os.Lstat(path)
		if err != nil || info.Mode().Type() != kind || !ownedByMe(info) || info.Mode().Perm()&0077 != 0 {
			return false
		}
	}
	return true
}

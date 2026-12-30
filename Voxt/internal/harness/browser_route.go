package harness

import (
	"regexp"
	"runtime"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/chromebridge"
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
)

// Only an explicit app chooses Safari or Firefox. A direct link does not
// itself require computer control. On Windows a task drives no browser app
// (there is no Safari, and its UI Automation tool leaves browsers to
// voxt_browser): a named one is Voxt's browser.
func browserRequest(words string) (app string, personal, direct bool) {
	for _, pattern := range []*regexp.Regexp{namedBrowser, browserSuffix} {
		if match := pattern.FindStringSubmatch(words); match != nil && !browserExtension.MatchString(words) {
			app = strings.ToLower(match[1])
			break
		}
	}
	personal = personalChrome.MatchString(words)
	if runtime.GOOS == "windows" {
		// Nor the user's Chrome: its extension's host is not on Windows.
		if app == "safari" || app == "firefox" || personal {
			app = "chrome"
		}
		personal = false
	}
	return app, personal, webTask.MatchString(words)
}

// BrowserProblem runs before submitting a draft that cannot work without the
// user's own Chrome: they ask for it, or for a mailbox that the setting opens
// there ("mailbox"). This is a capability hint only. Each step is still
// approved.
func BrowserProblem(words string, enabled bool, account string) string {
	words = strings.TrimSpace(words)
	app, personal, _ := browserRequest(words)
	mailbox := !personal && account == "chrome" && app == "" && mailboxRequest.MatchString(words)
	personal = personal || mailbox
	switch {
	case app == "" && !personal:
		return ""
	case !enabled:
		return "disabled"
	case !personal || app == "safari" || app == "firefox":
		return ""
	}
	if _, err := chromebridge.Account(); err != nil && mailbox {
		return "mailbox"
	} else if err != nil {
		return "missing"
	}
	return ""
}

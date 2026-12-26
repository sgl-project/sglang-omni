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
var (
	namedBrowser    = regexp.MustCompile(`(?i)^(?:(?:请|帮我|请帮我|麻烦)?\s*(?:用|使用|在|通过)|(?:please\s+)?(?:use|using|in|with|open in)\s+)\s*(safari|firefox|chrome)\b`)
	browserSuffix   = regexp.MustCompile(`(?i)^(?:please\s+)?(?:check|open|read|summarize|count|visit|browse)\s+[^\n]+\s+(?:in|using|with)\s+(safari|firefox|chrome)[.!?]?$`)
	personalChrome  = regexp.MustCompile(`(?i)(?:我的|个人|已登录的|当前的?)\s*chrome\b|\b(?:my|personal|signed[- ]in|current) chrome\b`)
	signedPage      = regexp.MustCompile(`(?i)(?:已登录|登录过)的?(?:网页|网站|页面|浏览器|标签页)|\b(?:signed|logged)[- ]in (?:page|site|browser|tab)\b`)
	existingTab     = regexp.MustCompile(`(?i)\b(?:current|existing|active|open|chrome) tabs?\b|(?:已有|当前|已打开|现有)的?标签页`)
	browserChange   = regexp.MustCompile(`(?i)\b(click|fill|type|submit|send|reply|archive|mark|delete|edit|post|upload|download|sign in|log in)\b|点击|点开|填写|输入|提交|发送|回复|归档|标[为记]|删除|编辑|上传|下载|登录账号`)
	mailDevelopment = regexp.MustCompile(`(?i)\b(api|script|debug|terminal|sdk)\b|脚本|代码|终端`)
	browserURL      = regexp.MustCompile(`(?i)https?://[^\s，。！？、；]+`)
)

func requestedBrowser(words string) string {
	for _, pattern := range []*regexp.Regexp{namedBrowser, browserSuffix} {
		if match := pattern.FindStringSubmatch(words); match != nil {
			return strings.ToLower(match[1])
		}
	}
	return ""
}

// BrowserProblem runs before submitting a draft. This is a capability
// hint only. Dispatch still checks the bridge and requests approval.
func BrowserProblem(words string, enabled, extension bool) string {
	words = strings.TrimSpace(words)
	app := requestedBrowser(words)
	personal := personalChrome.MatchString(words) || signedPage.MatchString(words)
	mail := mailTask.MatchString(words) && (mailAction.MatchString(words) || browserChange.MatchString(words)) && !mailDevelopment.MatchString(words)
	if app == "" && !personal && !mail && !(enabled && extension && webTask.MatchString(words)) {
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
	links := browserURL.FindAllString(words, 2)
	instruction := browserURL.ReplaceAllString(words, "")
	if browserChange.MatchString(instruction) || existingTab.MatchString(instruction) || len(links) > 1 {
		return "readonly"
	}
	if len(links) == 1 {
		u, err := url.Parse(links[0])
		if err != nil || len(links[0]) > 2048 || strings.Contains(links[0], `\`) ||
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

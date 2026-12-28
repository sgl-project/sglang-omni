package harness

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"
)

// Keep the requested browser fixed, but leave file work to the SDK's
// regular tools and their existing permission and backup policies.
func taskToolset(words string, computer bool) string {
	if !computer {
		return "normal"
	}
	words = strings.TrimSpace(words)
	app, personal, direct := browserRequest(words)
	if app == "safari" || app == "firefox" {
		return app
	}
	if app != "" || personal || direct || mailboxRequest.MatchString(words) {
		return "browser"
	}
	return "normal"
}

// ResumeFrom is the original request used only to select browser tools.
// It never enters the new prompt or authorizes navigation.
type ResumeFrom string

func (s *Session) taskPrompt(said request, reminder string, cfg Config, mode string) (string, error) {
	text := reminder + said.text()
	if _, desktop := desktopInvocation(cfg.Command); !desktop {
		return text + "\n\n" + standing(cfg), nil
	}
	suffix := ""
	switch mode {
	case "safari", "firefox":
		id := "com.apple.Safari"
		if mode == "firefox" {
			id = "org.mozilla.firefox"
		}
		suffix = "\n\nUse only voxt_computer with " + id + " for browsing. Read first. If the page is not visible, ask me to bring it forward."
	case "browser":
		suffix = "\n\nUse only voxt_browser for web access."
	}
	text += suffix
	// Bind the suffix to this exact prompt, including the browser choice.
	payload, err := json.Marshal(struct {
		Mode        string `json:"mode"`
		Digest      string `json:"digest"`
		SuffixBytes int    `json:"suffixBytes"`
		Rules       string `json:"rules"`
		// What the plugin compares later steps with.
		Words     string `json:"words"`
		Selection string `json:"selection"`
		Resumed   bool   `json:"resumed"`
	}{mode, fmt.Sprintf("%x", sha256.Sum256([]byte(text))), len(suffix), standing(cfg), said.words, said.selection, s.p.resumed})
	if err != nil {
		return "", err
	}
	reply, err := s.p.plugin(2*time.Second, "toolset", s.p.id, string(payload))
	if err != nil || !reply.OK {
		return "", errors.New("could not configure task tools")
	}
	return text, nil
}

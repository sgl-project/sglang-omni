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
	if computer {
		words = strings.TrimSpace(words)
		switch browser := requestedBrowser(words); browser {
		case "safari", "firefox":
			return browser
		case "chrome":
			return "browser"
		}
		if personalChrome.MatchString(words) || webTask.MatchString(words) || mailboxRequest.MatchString(words) {
			return "browser"
		}
	}
	return "normal"
}

// ResumeTools carries only a tool restriction. A saved request cannot
// authorize a URL shortcut or replay the action that was interrupted.
type ResumeTools struct{ mode string }

func ResumeToolsFor(words string) ResumeTools {
	return ResumeTools{taskToolset(words, true)}
}

func (s *Session) taskPrompt(text string, cfg Config, mode string) (string, error) {
	suffix := "\n\n" + standing(cfg)
	if _, desktop := desktopInvocation(cfg.Command); !desktop {
		return text + suffix, nil
	}
	snap := s.Snapshot()
	switch mode {
	case "safari", "firefox":
		id := "com.apple.Safari"
		if mode == "firefox" {
			id = "org.mozilla.firefox"
		}
		suffix += " Use only voxt_computer with " + id + " for browsing. Read first. If the page is not visible, ask me to bring it forward."
	case "browser":
		suffix += " Use only voxt_browser for web access."
	}
	text += suffix
	// Bind the suffix to this exact prompt, including the browser choice.
	payload, err := json.Marshal(struct {
		Mode        string `json:"mode"`
		Digest      string `json:"digest"`
		SuffixBytes int    `json:"suffixBytes"`
	}{mode, fmt.Sprintf("%x", sha256.Sum256([]byte(text))), len(suffix)})
	if err != nil {
		return "", err
	}
	reply, err := s.p.plugin(2*time.Second, "toolset", snap.ID, string(payload))
	if err != nil || !reply.OK {
		return "", errors.New("could not configure task tools")
	}
	return text, nil
}

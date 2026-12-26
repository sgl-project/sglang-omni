package harness

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"time"
)

// Start each user turn with the SDK's configured tools. A request can grow
// while it runs, so its first words cannot determine what it will need.
func (s *Session) taskPrompt(text string, cfg Config) (string, error) {
	suffix := "\n\n" + standing(cfg)
	text += suffix
	if _, desktop := desktopInvocation(cfg.Command); !desktop {
		return text, nil
	}
	// Identify only the host suffix for removal on later turns. Do not
	// pass user content through the plugin socket.
	payload, err := json.Marshal(struct {
		Digest      string `json:"digest"`
		SuffixBytes int    `json:"suffixBytes"`
	}{fmt.Sprintf("%x", sha256.Sum256([]byte(text))), len(suffix)})
	if err != nil {
		return "", err
	}
	reply, err := s.p.plugin(2*time.Second, "beginTurn", s.Snapshot().ID, string(payload))
	if err != nil || !reply.OK {
		return "", errors.New("could not prepare the task turn")
	}
	return text, nil
}

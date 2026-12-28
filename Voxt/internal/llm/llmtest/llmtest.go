// Package llmtest checks the requests a test's fake language model was
// sent.
package llmtest

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
)

// Conversation fails t unless reqs, in the order they were sent, are the
// turns of one conversation as a dictation's clean-up and a meeting's
// correction both send them (behavior.md 5.31c):
//   - every request starts with the same system prompt, so a service's
//     prompt cache keeps the turns before it;
//   - then come earlier turns and last the request's own user message;
//   - a turn is an earlier request's own user message and its answer, in
//     the order they were sent, never an empty answer (the Messages API
//     refuses one), and the same in every request that carries it.
func Conversation(t testing.TB, reqs []llm.Request) {
	t.Helper()
	if len(reqs) == 0 || len(reqs[0].Messages) == 0 {
		t.Fatal("no request to check")
	}
	system := reqs[0].Messages[0]
	own := map[string]int{}        // a request's own user message: its index
	answers := map[string]string{} // a turn's user message: its answer
	for i, req := range reqs {
		msgs := req.Messages
		if system.Role != llm.System || len(msgs) < 2 || len(msgs)%2 != 0 || msgs[0] != system || msgs[len(msgs)-1].Role != llm.User {
			t.Errorf("request %d: %d messages; want request 0's system prompt, the turns, then its own user message", i, len(msgs))
			continue
		}
		last := -1
		for j := 1; j < len(msgs)-1; j += 2 {
			user, answer := msgs[j], msgs[j+1]
			k, earlier := own[user.Content]
			switch {
			case user.Role != llm.User || answer.Role != llm.Assistant:
				t.Errorf("request %d: messages %d and %d are %s and %s, want a user message and its answer", i, j, j+1, user.Role, answer.Role)
			case !earlier || k <= last:
				t.Errorf("request %d: turn %d is not an earlier request's message, in the order sent", i, (j+1)/2)
			case answer.Content == "":
				t.Errorf("request %d: turn %d has an empty answer", i, (j+1)/2)
			case answers[user.Content] != "" && answers[user.Content] != answer.Content:
				t.Errorf("request %d: turn %d's answer differs from the one an earlier request carried", i, (j+1)/2)
			}
			last = max(last, k)
			if answers[user.Content] == "" {
				answers[user.Content] = answer.Content
			}
		}
		own[msgs[len(msgs)-1].Content] = i
	}
}

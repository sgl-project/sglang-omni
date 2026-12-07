package llm

import (
	"strconv"
	"testing"
)

// TestInConversationCarriesRecentTurns: a request carries every earlier
// turn up to MaxTurns, then drops the oldest MaxTurns/2 at a time, so the
// turns it starts with stay put for MaxTurns/2 requests.
func TestInConversationCarriesRecentTurns(t *testing.T) {
	own := []Message{{Role: System, Content: "s"}, {Role: User, Content: "now"}}
	for _, c := range []struct{ pairs, first int }{{3, 0}, {24, 0}, {25, 12}, {36, 12}, {37, 24}} {
		var turns []Message
		for i := range c.pairs {
			turns = append(turns, Message{Role: User, Content: strconv.Itoa(i)}, Message{Role: Assistant, Content: "a"})
		}
		msgs := InConversation(own, "", turns)
		if got, want := (len(msgs)-2)/2, c.pairs-c.first; got != want || msgs[1].Content != strconv.Itoa(c.first) {
			t.Errorf("%d turns: carried %d starting at %q, want %d starting at %d", c.pairs, got, msgs[1].Content, want, c.first)
		}
	}
}

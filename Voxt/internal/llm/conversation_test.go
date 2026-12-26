package llm

import (
	"strconv"
	"testing"
)

// TestInConversationCarriesEveryTurn: a dictation's request carries every
// earlier turn, however long the dictation, as it did before the meeting
// shared this helper.
func TestInConversationCarriesEveryTurn(t *testing.T) {
	own := []Message{{Role: System, Content: "s"}, {Role: User, Content: "now"}}
	var turns []Message
	for i := range 40 {
		turns = append(turns, Message{Role: User, Content: strconv.Itoa(i)}, Message{Role: Assistant, Content: "a"})
	}
	msgs := InConversation(own, "", turns)
	if got := (len(msgs) - 2) / 2; got != 40 || msgs[1].Content != "0" {
		t.Errorf("carried %d turns starting at %q, want all 40 from 0", got, msgs[1].Content)
	}
}

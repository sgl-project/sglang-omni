package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

// TestFollowUpNotSaidTwice: a follow-up shows in the composer while it is
// recorded, and in the chat only once it is sent.
func TestFollowUpNotSaidTwice(t *testing.T) {
	for _, tc := range []struct {
		name string
		snap session.Snapshot
		want bool
	}{
		{"recording", session.Snapshot{State: session.Recording, Partial: "make it shorter"}, false},
		{"recognizing", session.Snapshot{State: session.Recognizing, Partial: "make it shorter"}, false},
		{"polishing", session.Snapshot{State: session.Composing, Polishing: true, Raw: "make it shorter"}, false},
		{"sent", session.Snapshot{State: session.Composing, Raw: "make it shorter"}, true},
	} {
		input := sessionCardProjectionInput{Chat: true, Snapshot: tc.snap, Answer: answerCard{open: true, turns: make([]compose.Turn, 1)}}
		if _, n := buildSessionCardLiveTail(input, true); (n > 0) != tc.want {
			t.Errorf("%s: %d blocks in the chat", tc.name, n)
		}
	}
}

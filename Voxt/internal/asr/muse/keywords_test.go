package muse

import (
	"fmt"
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

// A long dictionary is cut from its end, where the terms changed longest ago
// are, live and for a recording.
func TestKeywordsAreLimited(t *testing.T) {
	client, err := New(asr.Config{Key: "k"})
	if err != nil {
		t.Fatal(err)
	}
	var hints []string
	for i := range 500 {
		hints = append(hints, fmt.Sprintf("term%d", i))
	}
	// The help in Settings promises a budget of about 100 tokens, not 100 terms.
	hints[0] = "two words"
	for _, encoding := range []string{"PCM_16KHZ", "WAV"} {
		if got := client.settings(encoding, "en", hints).Keywords; !slices.Equal(got, hints[:99]) {
			t.Errorf("%s: got %d keywords, want the first 99 (100 tokens)", encoding, len(got))
		}
	}
}

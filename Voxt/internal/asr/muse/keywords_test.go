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
	for _, encoding := range []string{"PCM_16KHZ", "WAV"} {
		if got := client.settings(encoding, "en", hints).Keywords; !slices.Equal(got, hints[:maxKeywordTokens]) {
			t.Errorf("%s: %d keywords, first %q", encoding, len(got), got[:3])
		}
	}
}

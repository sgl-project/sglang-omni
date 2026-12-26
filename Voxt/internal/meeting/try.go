package meeting

// The test in Settings of the meeting instructions: a few lines of text through the
// same requests a meeting's transcript goes through.

import (
	"context"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TryCorrection corrects text's lines as CorrectTranscript does a meeting's.
// A line the answer leaves out stays as it was.
func TryCorrection(ctx context.Context, chat SummaryChat, tc TranscriptContext, style string, tuning settings.MeetingTuning, text string) (string, error) {
	lines := strings.Split(strings.TrimSpace(text), "\n")
	batch := make([]store.MeetingSegment, len(lines))
	for i, line := range lines {
		batch[i] = store.MeetingSegment{Idx: i, Text: line}
	}
	c := &corrector{chat: chat, tc: tc, style: style, tuning: tuning, now: time.Now}
	fixed, err := c.batch(ctx, batch)
	if err != nil {
		return "", err
	}
	for i := range lines {
		if line, ok := fixed[i]; ok {
			lines[i] = line
		}
	}
	return strings.Join(lines, "\n"), nil
}

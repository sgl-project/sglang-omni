package main

import (
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
)

func TestMeetingCardRemainingTimeNeedsEnoughProgress(t *testing.T) {
	now := time.Now()
	snap := meeting.Snapshot{ID: "m1", State: meeting.StateFinishing, Stage: meeting.StageTranscribing,
		Since: now.Add(-40 * time.Second), Progress: 0.4}
	v := buildMeetingOverlayViewState(i18n.NewTranslator("en"), snap, meetingCardInput{Now: now})
	if !strings.Contains(v.Note, "40%") || !strings.Contains(v.Note, "about 1:00 left") {
		t.Errorf("progress with an estimate = %q", v.Note)
	}
	snap.Progress = 0.05
	v = buildMeetingOverlayViewState(i18n.NewTranslator("en"), snap, meetingCardInput{Now: now})
	if !strings.Contains(v.Note, "5%") || strings.Contains(v.Note, "about") || strings.Contains(v.Note, "left") {
		t.Errorf("early progress without a reliable estimate = %q", v.Note)
	}
}

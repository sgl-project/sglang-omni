package main

import (
	"fmt"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
)

// TestMeetingStartNoGPU: a meeting whose local speech model cannot run on
// this computer says what it needs, as dictation does.
func TestMeetingStartNoGPU(t *testing.T) {
	err := &meeting.StartError{Guidance: meeting.GuidanceModel, Err: fmt.Errorf("%w: no usable NVIDIA GPU: none found", asr.ErrNoGPU)}
	for locale, want := range map[string]string{"en": "NVIDIA GeForce RTX 20", "zh-Hans": "显卡"} {
		if s := buildMeetingStartViewState(i18n.NewTranslator(locale), err); s.Code != meeting.GuidanceModel || !strings.Contains(s.Text, want) {
			t.Errorf("%s: %+v, want %q", locale, s, want)
		}
	}
}

package session

import (
	"errors"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

// verifyVoiceprint gates recognition/delivery when owner voiceprint matching is enabled.
func (r *run) verifyVoiceprint(stream asr.Stream) bool {
	cfg := r.m.cfg
	if !r.settings.Audio.Voiceprint.Enabled || cfg.Voiceprint == nil {
		return true
	}
	pcm, readErr := r.pcm.bytes()
	if readErr != nil || len(pcm) == 0 {
		return true
	}
	matched, score, vErr := cfg.Voiceprint.Verify(r.ctx, pcm)
	if vErr != nil {
		r.logf("warning", "voiceprint verification failed: %v", vErr)
		if stream != nil {
			_ = r.stopStreamReader(stream)
		}
		r.m.end(r, Cancelled, func(s *Snapshot) {
			s.Problem = &Problem{Code: ProblemVoiceprintRejected, Err: vErr}
		}, nil)
		return false
	}
	if !matched {
		r.logf("info", "voiceprint rejected (score=%.3f): discarding non-owner speech", score)
		if stream != nil {
			_ = r.stopStreamReader(stream)
		}
		r.m.end(r, Cancelled, func(s *Snapshot) {
			s.Problem = &Problem{Code: ProblemVoiceprintRejected, Err: errors.New("speaker did not match enrolled voiceprint")}
		}, nil)
		return false
	}
	r.logf("info", "voiceprint matched (score=%.3f)", score)
	return true
}

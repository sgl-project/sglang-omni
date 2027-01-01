package session

import (
	"context"
	"errors"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

// VoiceprintOutcome reports segment-level owner speech verification and optional filtering.
type VoiceprintOutcome struct {
	Matched         bool
	Filtered        bool
	PCM             []byte
	Score           float64
	BestScore       float64
	MinScore        float64
	KeptSegments    int
	DroppedSegments int
	KeptDuration    time.Duration
	DroppedDuration time.Duration
}

// VoiceprintFilter optionally removes non-owner speech segments from a recording
// instead of rejecting the entire utterance when another voice is mixed in.
type VoiceprintFilter interface {
	FilterOwner(ctx context.Context, pcm []byte) (VoiceprintOutcome, error)
}

// verifyVoiceprint gates recognition/delivery when owner voiceprint matching is enabled.
// When the verifier implements VoiceprintFilter and detects mixed non-owner segments,
// it returns the filtered owner-only PCM so only the owner's speech is transcribed.
func (r *run) verifyVoiceprint(stream asr.Stream, said string) ([]byte, bool) {
	cfg := r.m.cfg
	if !r.settings.Audio.Voiceprint.Enabled || cfg.Voiceprint == nil {
		r.head.ask(said)
		return nil, true
	}
	pcm, readErr := r.pcm.bytes()
	if readErr != nil || len(pcm) == 0 {
		r.head.ask(said)
		return nil, true
	}

	if filter, ok := cfg.Voiceprint.(VoiceprintFilter); ok {
		out, vErr := filter.FilterOwner(r.ctx, pcm)
		if vErr != nil {
			r.logf("warning", "voiceprint verification failed: %v", vErr)
			if stream != nil {
				_ = r.stopStreamReader(stream)
			}
			r.m.end(r, Cancelled, func(s *Snapshot) {
				s.Problem = &Problem{Code: ProblemVoiceprintRejected, Err: vErr}
			}, nil)
			return nil, false
		}
		if !out.Matched {
			r.logf("info", "voiceprint rejected (score=%.3f, best=%.3f): discarding non-owner speech", out.Score, out.BestScore)
			if stream != nil {
				_ = r.stopStreamReader(stream)
			}
			r.m.end(r, Cancelled, func(s *Snapshot) {
				s.Problem = &Problem{Code: ProblemVoiceprintRejected, Err: errors.New("speaker did not match enrolled voiceprint")}
			}, nil)
			return nil, false
		}
		if out.Filtered && len(out.PCM) > 0 {
			r.logf(
				"info",
				"voiceprint filtered: kept %d/%d segments (kept %v, dropped %v non-owner speech, score=%.3f, best=%.3f, min=%.3f)",
				out.KeptSegments,
				out.KeptSegments+out.DroppedSegments,
				out.KeptDuration.Round(time.Millisecond),
				out.DroppedDuration.Round(time.Millisecond),
				out.Score,
				out.BestScore,
				out.MinScore,
			)
			return out.PCM, true
		}
		r.logf("info", "voiceprint matched (score=%.3f, %d segments)", out.Score, out.KeptSegments)
		r.head.ask(said)
		return nil, true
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
		return nil, false
	}
	if !matched {
		r.logf("info", "voiceprint rejected (score=%.3f): discarding non-owner speech", score)
		if stream != nil {
			_ = r.stopStreamReader(stream)
		}
		r.m.end(r, Cancelled, func(s *Snapshot) {
			s.Problem = &Problem{Code: ProblemVoiceprintRejected, Err: errors.New("speaker did not match enrolled voiceprint")}
		}, nil)
		return nil, false
	}
	r.logf("info", "voiceprint matched (score=%.3f)", score)
	r.head.ask(said)
	return nil, true
}

// switchToFilteredFile discards any unfiltered live stream when voiceprint filtering
// removed non-owner segments, returning true when FileTranscriber should transcribe filteredPCM.
func (r *run) switchToFilteredFile(filteredPCM []byte, stream *asr.Stream, early **streamEnd, openDone *chan openResult) bool {
	if len(filteredPCM) == 0 {
		return false
	}
	if _, canFile := r.svc.ASR.(asr.FileTranscriber); !canFile {
		r.logf("warning", "voiceprint filtered non-owner speech, but %s does not support file transcription; using stream", r.svc.ASRInfo.ID)
		return false
	}
	if *stream != nil {
		_ = r.stopStreamReader(*stream)
		*stream = nil
		r.stream = nil
	}
	*early = nil
	if *openDone != nil {
		ch := *openDone
		*openDone = nil
		go func() {
			if o := <-ch; o.st != nil {
				o.st.Close()
			}
		}()
	}
	return true
}

func (r *run) fileAudioPCM(useFiltered bool, filteredPCM []byte) ([]byte, error) {
	if useFiltered {
		return filteredPCM, nil
	}
	return r.pcm.bytes()
}

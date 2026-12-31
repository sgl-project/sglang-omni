package session

import (
	"context"
	"errors"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

// VoiceFilter checks a short microphone window locally before any of it
// reaches the session buffer, stored recordings, or a speech service.
type VoiceFilter func(context.Context, []byte) (bool, error)

const (
	ProblemVoicePartial  = "voicePartial"
	ProblemVoiceMismatch = "voiceMismatch"
	ProblemVoiceFilter   = "voiceFilter"
)

var (
	errVoiceSilent   = errors.New("no speech in voice windows")
	errVoiceMismatch = errors.New("no matching voice")
	errVoiceFilter   = errors.New("could not check the voice")
)

func (r *run) recordAudio(ctx context.Context, params proto.CaptureParams) (proto.CaptureResult, error) {
	cfg := r.m.cfg
	match := r.voiceFilter
	r.voiceFilter = nil
	if match == nil {
		return cfg.Audio.Record(ctx, r.id, params, r.onAudio)
	}

	// Never block the shared capture callback on the encoder. Keep at most
	// eight pending windows in RAM. Stop this listener on overload instead of
	// passing unchecked audio through or accumulating an unlimited backlog.
	parent := ctx
	ctx, cancel := context.WithCancel(parent)
	defer cancel()
	windows := make(chan []byte, 8)
	done := make(chan error, 1)
	go func() {
		err := r.keepMatching(ctx, match, windows)
		if err != nil {
			cancel()
		}
		done <- err
	}()
	const window = 2 * asr.BytesPerSecond
	var pending []byte
	overflow := false
	res, err := cfg.Audio.Record(ctx, r.id, params, func(ev AudioEvent) {
		if ev.PCM == nil {
			r.onAudio(ev)
			return
		}
		if ctx.Err() != nil {
			return
		}
		// Track microphone startup on the capture clock, before the encoder
		// delays or drops frames. Only matched PCM reaches the buffer.
		r.noteStart(ev.PCM.Data)
		// Hold a short tail for the next word rather than comparing an
		// unrecognizably short final fragment in isolation.
		pending = append(pending, ev.PCM.Data...)
		for len(pending) >= window+asr.BytesPerSecond*3/4 {
			select {
			case windows <- pending[:window:window]:
				pending = pending[window:]
			default:
				overflow = true
				cancel()
				return
			}
		}
	})
	// The capture has stopped. The local encoder may still have queued
	// windows, which are independent of the helper stop deadline.
	r.drainingVoice.Store(true)
	if err == nil && len(pending) > 0 {
		select {
		case windows <- pending:
		case <-ctx.Done():
		}
	}
	close(windows)
	verdict := <-done
	if parent.Err() != nil {
		return res, parent.Err()
	}
	if overflow || errors.Is(verdict, errVoiceFilter) {
		return res, errVoiceFilter
	}
	if err != nil {
		return res, err
	}
	return res, verdict
}

func (r *run) keepMatching(ctx context.Context, match VoiceFilter, windows <-chan []byte) error {
	matched := false
	for pcm := range windows {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		ok, err := match(ctx, pcm)
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if err != nil {
			return errVoiceFilter
		}
		if ok {
			r.pcm.append(pcm)
			matched = true
		} else {
			if vad.Analyze(pcm, asr.SampleRate, vad.Params{}).Speech {
				r.voiceFiltered.Store(true)
			}
			if !matched {
				continue
			}
			// Preserve the pause between accepted utterances without retaining
			// a rejected speaker's audio.
			r.pcm.append(make([]byte, len(pcm)))
		}
	}
	if !matched {
		if !r.voiceFiltered.Load() {
			return errVoiceSilent
		}
		return errVoiceMismatch
	}
	return nil
}

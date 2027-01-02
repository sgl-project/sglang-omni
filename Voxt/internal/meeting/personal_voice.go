package meeting

import (
	"context"
	"errors"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

// PersonalVoice lives only until the user switches it off or quits. Its model
// is separate from meeting diarization, with its own revocable permission.
type PersonalVoice struct {
	model  *VoiceModel
	sample voiceVector
}

var errVoiceSample = errors.New("cannot verify this voice sample")

// PersonalVoice makes a reference from a user-selected clip of their own voice.
// Audio is mono PCM16 at 16 kHz. Neither the clip nor its path is retained.
func (m *VoiceModel) PersonalVoice(ctx context.Context, pcm []byte) (*PersonalVoice, error) {
	if len(pcm) < 3*asr.BytesPerSecond || len(pcm) > 12*asr.BytesPerSecond || len(pcm)%2 != 0 {
		return nil, errVoiceSample
	}
	var samples int
	for _, s := range vad.Analyze(pcm, asr.SampleRate, vad.Params{}).Segments {
		samples += s.End - s.Start
	}
	if samples < 2*asr.SampleRate {
		return nil, errVoiceSample
	}
	v, err := m.personalEmbedding(ctx, pcm)
	if err != nil {
		return nil, err
	}
	return &PersonalVoice{model: m, sample: v}, nil
}

func (m *VoiceModel) personalEmbedding(ctx context.Context, pcm []byte) (voiceVector, error) {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	stop := context.AfterFunc(m.consent, cancel)
	defer stop()
	if m.consent.Err() != nil || ctx.Err() != nil {
		return voiceVector{}, errVoiceSample
	}
	vectors, err := m.encode(ctx, [][]byte{pcm})
	if err != nil || m.consent.Err() != nil || ctx.Err() != nil || len(vectors) != 1 || !vectors[0].normalize() {
		return voiceVector{}, errVoiceSample
	}
	return vectors[0], nil
}

// Matches compares a short microphone window with the user's reference.
// This is a best-effort speech filter, never an authentication check.
func (v *PersonalVoice) Matches(ctx context.Context, pcm []byte) (bool, error) {
	if v.model.consent.Err() != nil || ctx.Err() != nil {
		return false, errVoiceSample
	}
	if len(pcm) < asr.BytesPerSecond*3/4 || !vad.Analyze(pcm, asr.SampleRate, vad.Params{}).Speech {
		return false, nil
	}
	// meeting_voice_encoder accepts 2–12 seconds. Repeat only this same
	// short turn to meet its minimum, never a previous speaker's samples.
	// The session still recognizes the original bytes exactly once.
	if len(pcm) < 2*asr.BytesPerSecond {
		padded := make([]byte, 2*asr.BytesPerSecond)
		for off := 0; off < len(padded); off += len(pcm) {
			copy(padded[off:], pcm)
		}
		pcm = padded
	}
	candidate, err := v.model.personalEmbedding(ctx, pcm)
	if err != nil {
		return false, err
	}
	var score float64
	for i, x := range candidate {
		score += float64(x) * float64(v.sample[i])
	}
	// Use the same cosine threshold as the CAM++ meeting matcher.
	return score > 0.60, nil
}

// Revoke cancels pending comparisons, including ones on an existing session.
func (v *PersonalVoice) Revoke() { v.model.Revoke() }

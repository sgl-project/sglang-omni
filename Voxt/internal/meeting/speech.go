package meeting

import (
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

const speechFrame = 10 * time.Millisecond

// Speech reports whether anyone is talking and how long it has been quiet (C1-2).
// With a Silero ModelStream it uses speech probability vs Threshold(); otherwise energy VAD.
type Speech struct {
	rate          int
	frameBytes    int
	model         vad.ModelStream
	modelSpeaking bool
	modelBroken   bool
	energy        *vad.Detector
	pending       []byte
	pos           time.Duration
	lastSpeech    time.Duration
	hasSpeech     bool
}

// NewSpeech builds a tracker for PCM16 mono at rate Hz (0 → 16 kHz).
func NewSpeech(rate int, model vad.ModelStream) *Speech {
	if rate <= 0 {
		rate = vad.DefaultRate
	}
	fb := rate * int(speechFrame/time.Millisecond) / 1000 * 2
	s := &Speech{rate: rate, frameBytes: fb, model: model}
	if model == nil {
		s.energy = vad.NewDetector(rate, vad.Defaults())
	}
	return s
}

// HasModel reports whether speech detection is backed by an active neural VAD
// stream rather than the energy fallback.
func (s *Speech) HasModel() bool { return s.model != nil && !s.modelBroken }

// SpokeSince says whether a frame after t (on the pushed audio's
// timeline) was speech.
func (s *Speech) SpokeSince(t time.Duration) bool { return s.hasSpeech && s.lastSpeech > t }

// Push ingests PCM and returns whether the latest frame is speech and silence since last speech.
func (s *Speech) Push(pcm []byte) (speaking bool, silence time.Duration) {
	if len(s.pending) > 0 {
		pcm = append(append([]byte(nil), s.pending...), pcm...)
		s.pending = nil
	}
	for off := 0; off+s.frameBytes <= len(pcm); off += s.frameBytes {
		frame := pcm[off : off+s.frameBytes]
		frameEnd := s.pos + speechFrame
		speaking = s.frameSpeaking(frame)
		if speaking {
			s.hasSpeech = true
			s.lastSpeech = frameEnd
		}
		s.pos = frameEnd
	}
	if tail := pcm[len(pcm)/s.frameBytes*s.frameBytes:]; len(tail) > 0 {
		s.pending = append(s.pending[:0], tail...)
	}
	silence = 0
	if s.hasSpeech {
		silence = s.pos - s.lastSpeech
		if !speaking {
			return false, silence
		}
	}
	return speaking, silence
}

func (s *Speech) frameSpeaking(pcm []byte) bool {
	if s.model != nil && !s.modelBroken {
		probs, err := s.model.Feed(pcm)
		if err != nil {
			s.modelBroken = true
			if s.energy == nil {
				s.energy = vad.NewDetector(s.rate, vad.Defaults())
			}
		} else {
			if len(probs) > 0 {
				thr := s.model.Threshold()
				s.modelSpeaking = false
				for _, p := range probs {
					if p >= thr {
						s.modelSpeaking = true
						break
					}
				}
			}
			return s.modelSpeaking
		}
	}
	if s.energy == nil {
		s.energy = vad.NewDetector(s.rate, vad.Defaults())
	}
	s.energy.Write(pcm)
	return s.energy.Speaking()
}

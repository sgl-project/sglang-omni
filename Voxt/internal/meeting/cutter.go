package meeting

import (
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

const (
	cutterRate         = 16000
	cutterFrame        = 10 * time.Millisecond
	cutterFrameBytes   = int(cutterRate*cutterFrame/time.Second) * 2
	cutterSilenceCut   = 450 * time.Millisecond
	cutterMinUtterance = 350 * time.Millisecond
	// cutterMinRest is the speech that keeps what a cut at the longest
	// utterance leaves: it is the same sentence going on, not a cough, and
	// may be one short word.
	cutterMinRest     = 100 * time.Millisecond
	cutterMaxSegment  = 7 * time.Second
	cutterPreRoll     = 300 * time.Millisecond
	cutterQuietSearch = time.Second
	cutterQuietWindow = 100 * time.Millisecond
)

// Cutter splits a PCM16 mono stream into utterances for file-mode ASR (Voxt 1.x quality tier).
type Cutter struct {
	captionLimit  time.Duration
	model         vad.ModelStream
	modelSpeaking bool
	modelBroken   bool
	energy        *vad.Detector
	pos           time.Duration
	pending       []byte
	ring          []byte
	buf           []byte
	utterStart    time.Duration
	speechAt      int    // byte offset where voiced audio starts in buf
	voiced        []bool // whether each frame of buf is speech
	minVoiced     time.Duration
	inUtter       bool
	silence       time.Duration
}

// SetModel attaches an optional Silero VAD stream so Cutter classifies speech
// by neural probabilities rather than the energy fallback.
func (c *Cutter) SetModel(model vad.ModelStream) {
	c.model = model
	c.modelSpeaking = false
	c.modelBroken = false
}

// Push ingests PCM16 mono at 16 kHz and returns any completed utterances.
func (c *Cutter) Push(pcm []byte) []Utterance {
	if len(c.pending) > 0 {
		pcm = append(append([]byte(nil), c.pending...), pcm...)
		c.pending = nil
	}
	var out []Utterance
	for off := 0; off+cutterFrameBytes <= len(pcm); off += cutterFrameBytes {
		out = append(out, c.pushFrame(pcm[off:off+cutterFrameBytes])...)
	}
	if tail := pcm[len(pcm)/cutterFrameBytes*cutterFrameBytes:]; len(tail) > 0 {
		c.pending = append(c.pending[:0], tail...)
	}
	return out
}

func (c *Cutter) pushFrame(frame []byte) []Utterance {
	c.appendRing(frame)
	speech := c.frameSpeaking(frame)
	var out []Utterance
	if !c.inUtter {
		if !speech {
			c.pos += cutterFrame
			return nil
		}
		c.startUtterance()
	}
	c.buf = append(c.buf, frame...)
	c.voiced = append(c.voiced, speech)
	if speech {
		c.silence = 0
	} else {
		c.silence += cutterFrame
	}
	end := c.pos + cutterFrame
	if c.silence >= cutterSilenceCut {
		if u, ok := c.finalize(end, true); ok {
			out = append(out, u)
		}
		c.resetUtter()
	} else if end-c.utterStart >= cutterMaxSegment || c.captionLimit > 0 && end-c.utterStart >= c.captionLimit {
		if u, ok := c.cutAtQuietest(end); ok {
			out = append(out, u)
		}
	}
	c.pos = end
	return out
}

// Flush returns a partial utterance still buffered (pause/end).
func (c *Cutter) Flush() []Utterance {
	if !c.inUtter || len(c.buf) == 0 {
		return nil
	}
	end := c.pos
	u := Utterance{Start: c.utterStart, End: end, PCM: append([]byte(nil), c.buf...)}
	c.resetUtter()
	return []Utterance{u}
}

func (c *Cutter) startUtterance() {
	c.inUtter = true
	c.utterStart = c.pos
	if len(c.ring) > 0 {
		c.buf = append(append([]byte(nil), c.ring...), c.buf...)
		if c.utterStart > cutterPreRoll {
			c.utterStart -= cutterPreRoll
		} else {
			c.utterStart = 0
		}
	}
	c.speechAt = len(c.buf)
	c.voiced = make([]bool, len(c.buf)/cutterFrameBytes) // the pre-roll
	c.minVoiced = cutterMinUtterance
	c.silence = 0
}

func (c *Cutter) appendRing(frame []byte) {
	maxRing := int(cutterRate*cutterPreRoll/time.Second) * 2
	c.ring = append(c.ring, frame...)
	if len(c.ring) > maxRing {
		c.ring = c.ring[len(c.ring)-maxRing:]
	}
}

func (c *Cutter) finalize(end time.Duration, minLen bool) (Utterance, bool) {
	if minLen && c.voicedDur() < c.minVoiced {
		return Utterance{}, false
	}
	return Utterance{
		Start: c.utterStart,
		End:   end,
		PCM:   append([]byte(nil), c.buf...),
	}, true
}

func (c *Cutter) cutAtQuietest(end time.Duration) (Utterance, bool) {
	cut := quietestCutOffset(c.buf, cutterQuietSearch, cutterQuietWindow)
	if cut <= 0 {
		return c.finalize(end, true)
	}
	first := c.buf[:cut]
	u := Utterance{
		Start: c.utterStart,
		End:   c.utterStart + pcmDuration(first),
		PCM:   append([]byte(nil), first...),
	}
	c.buf = c.buf[cut:]
	c.utterStart = u.End
	c.speechAt = 0
	c.voiced = c.voiced[len(c.voiced)-len(c.buf)/cutterFrameBytes:]
	c.minVoiced = cutterMinRest
	c.silence = 0
	return u, true
}

// voicedDur is how much of buf is speech.
func (c *Cutter) voicedDur() time.Duration {
	var d time.Duration
	for _, v := range c.voiced {
		if v {
			d += cutterFrame
		}
	}
	return d
}

func (c *Cutter) frameSpeaking(frame []byte) bool {
	if c.model != nil && !c.modelBroken {
		probs, err := c.model.Feed(frame)
		if err != nil {
			c.modelBroken = true
		} else {
			if len(probs) > 0 {
				thr := c.model.Threshold()
				c.modelSpeaking = false
				for _, p := range probs {
					if p >= thr {
						c.modelSpeaking = true
						break
					}
				}
			}
			return c.modelSpeaking
		}
	}
	if c.energy == nil {
		// Cutter enforces its own silence cut (450 ms) and minimum utterance
		// duration (350 ms), so the detector uses minimal hangover while
		// keeping the default 60 ms onset to reject transient clicks/typing
		// and tracking the adaptive noise floor and stationary appliance noise.
		c.energy = vad.NewDetector(cutterRate, vad.Params{FrameMS: 10, OnsetMS: 60, HangoverMS: 20})
	}
	c.energy.Write(frame)
	return c.energy.Speaking()
}

func (c *Cutter) resetUtter() {
	c.buf = nil
	c.speechAt = 0
	c.voiced = nil
	c.inUtter = false
	c.silence = 0
}

func pcmDuration(pcm []byte) time.Duration {
	samples := len(pcm) / 2
	if samples == 0 {
		return 0
	}
	return time.Duration(samples) * time.Second / cutterRate
}

// quietestCutOffset is the middle of the quietest window of the last
// search of pcm, in bytes; 0 when pcm is shorter than the window.
func quietestCutOffset(pcm []byte, search, window time.Duration) int {
	n, w := len(pcm)/2, int(cutterRate*window/time.Second)
	if n < w {
		return 0
	}
	return vad.Quietest(pcm, n-min(int(cutterRate*search/time.Second), n), n, w) * 2
}

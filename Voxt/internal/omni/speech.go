package omni

import (
	"context"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

// socketMsg is one item queued for live.write: raw is a pre-encoded WebSocket
// JSON frame (control messages or audio when no pauseCut is active); pcm is
// raw PCM16 audio filtered through pauseCut on the writer goroutine so Silero
// never blocks Send.
type socketMsg struct {
	pcm []byte
	raw []byte
}

// speechOnly is what of pcm a SpeechOnly model gets: the speech Silero
// finds, each pause over LongGapMS shortened (vad.Compact); false when
// there is none, and nothing is sent. MOSS answers audio without speech
// with words ("The.", subtitle credits, a refusal), and a long pause with
// timestamps or another language. Without Silero, or when it fails, pcm
// itself.
func (a *ASR) speechOnly(ctx context.Context, pcm []byte) ([]byte, bool) {
	return a.speechOnlyTimed(ctx, 0, pcm)
}

func (a *ASR) speechOnlyTimed(ctx context.Context, requestID uint64, pcm []byte) ([]byte, bool) {
	if !a.spec.ASR.SpeechOnly || a.vad == nil {
		if a.spec.ASR.SpeechOnly && a.vad == nil && a.energyNoSpeech(pcm) {
			return nil, false
		}
		return pcm, true
	}
	started := time.Now()
	segs, err := a.vad.speechTimed(ctx, requestID, pcm, sampleRate, *a.vad.spec.VAD)
	logRequestStage(a.rt, requestID, "vad", "total", started, len(pcm), 0)
	if err != nil {
		if ctx.Err() == nil {
			a.rt.logf("warning", "%s: looking for the speech to send: %v", a.spec.ID, err)
		}
		return pcm, true
	}
	if len(segs) == 0 {
		return nil, false
	}
	started = time.Now()
	params := vad.Params{}
	if a.spec.Kind == kindMoss && len(pcm) > mossWindowBytes {
		// Whatever it saves: what is saved so far must not decide whether the
		// first window is the one the Final sends (prefillWindow).
		params.MinSavingMS = 1
	}
	compacted := vad.Compact(pcm, sampleRate, vad.Analysis{Segments: segs, Speech: true}, params)
	logRequestStage(a.rt, requestID, "compact", "total", started, len(pcm), len(compacted.PCM))
	return compacted.PCM, true
}

// energyNoSpeech is the fallback when Silero is unavailable: no energy-based
// speech was ever heard in pcm.
func (a *ASR) energyNoSpeech(pcm []byte) bool {
	d := vad.NewDetector(sampleRate, vad.Defaults())
	d.Write(pcm)
	return !d.Heard()
}

// speechFreeBelow is Silero's speech probability under which audio counts
// as having no speech when the question is whether to recognise it at
// all. It is lower than the detector's own (VADTuning.Threshold), and the
// question has no shortest speech (VADTuning.MinSpeech, which drops a
// word of 100 ms): leaving speech out loses the user's words, while
// recognising audio without speech only does what it did before
// (behavior.md 3.6b).
const speechFreeBelow = 0.2

// anySpeech is t for the question whether audio has speech at all.
func anySpeech(t VADTuning) VADTuning {
	t.Threshold, t.MinSpeech = speechFreeBelow, 0
	return t
}

// speechFree says whether pcm, the audio of one request, has no speech, so
// that there is nothing in it to recognise. Told the language, Qwen3-ASR
// writes words for such audio: its context when it has one, else words of
// its own ("Okay."); it does not once the request has speech (#5224).
// False without Silero, when it fails, and when it has not answered within
// vad.ModelTimeout: Stop waits for the answer about the tail.
func (a *ASR) speechFree(ctx context.Context, pcm []byte) bool {
	if a.vad == nil {
		return false
	}
	vadContext, cancel := context.WithTimeout(ctx, vad.ModelTimeout)
	segs, err := a.vad.speechTimed(vadContext, 0, pcm, sampleRate, anySpeech(*a.vad.spec.VAD))
	cancel()
	if err != nil {
		if ctx.Err() == nil {
			a.rt.logf("warning", "%s: looking for speech before recognising: %v", a.spec.ID, err)
		}
		return false
	}
	if len(segs) > 0 {
		return false
	}
	a.rt.logf("info", "%s: no speech in %v of audio, which is not recognised", a.spec.ID, asr.Duration(pcm, sampleRate).Round(10*time.Millisecond))
	return true
}

// stricterSpeechFree is the second, stricter look used before recognising
// noisy audio without the prompt and language. It returns false without
// Silero, on error, or on timeout; those cases are covered by trimEcho's
// plain re-listen instead.
func (a *ASR) stricterSpeechFree(ctx context.Context, pcm []byte) bool {
	if a.vad == nil {
		return false
	}
	tuning := *a.vad.spec.VAD
	tuning.Threshold = 0.5
	tuning.MinSpeech = 250 * time.Millisecond
	vadContext, cancel := context.WithTimeout(ctx, vad.ModelTimeout)
	segs, err := a.vad.speechTimed(vadContext, 0, pcm, sampleRate, tuning)
	cancel()
	return err == nil && len(segs) == 0
}

// pauseCut keeps a SpeechOnly model's live pauses and background noise off its
// realtime socket: the server decodes fixed windows, and one without speech
// comes back as words. With a Silero ModelStream it uses neural speech
// probabilities (falling back to vad.Detector on error or when nil). It passes
// the speech, PreRollMS before it and GapKeepMS/2 after it. push and setModel
// are called on the writer goroutine only; close is safe concurrently.
type pauseCut struct {
	d             *vad.Detector
	mu            sync.Mutex
	ms            vad.ModelStream
	closed        bool
	modelBroken   bool // writer goroutine only
	modelSpeaking bool // writer goroutine only
	keep          int  // bytes passed after the speech
	preRoll       int  // bytes
	after         int  // bytes passed since the speech
	heard         bool // there was speech; writer goroutine only
	silent        int  // bytes since the speech; writer goroutine only
	held          []byte
}

func newPauseCut() *pauseCut {
	return newPauseCutWithModel(nil)
}

func newPauseCutWithModel(ms vad.ModelStream) *pauseCut {
	p := vad.Defaults()
	bytesOf := func(ms int) int { return ms * sampleRate / 1000 * 2 }
	keep := bytesOf(p.GapKeepMS / 2)
	return &pauseCut{d: vad.NewDetector(sampleRate, p), ms: ms, keep: keep, preRoll: bytesOf(p.PreRollMS), after: keep}
}

func (c *pauseCut) setModel(ms vad.ModelStream) {
	if ms == nil {
		return
	}
	c.mu.Lock()
	if c.closed {
		c.mu.Unlock()
		ms.Close()
		return
	}
	c.ms = ms
	c.mu.Unlock()
}

func (c *pauseCut) close() {
	c.mu.Lock()
	c.closed = true
	ms := c.ms
	c.ms = nil
	c.mu.Unlock()
	if ms != nil {
		ms.Close()
	}
}

func (c *pauseCut) frameSpeaking(frame []byte) bool {
	c.d.Write(frame)
	c.mu.Lock()
	ms := c.ms
	c.mu.Unlock()
	if ms != nil && !c.modelBroken {
		probs, err := ms.Feed(frame)
		if err != nil {
			c.modelBroken = true
			c.close()
		} else {
			if len(probs) > 0 {
				thr := ms.Threshold()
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
	return c.d.Speaking()
}

// push takes the next chunk and returns what to send (nil in a pause)
// and the bytes it dropped for good: the session counts them as
// previewed, so Salvage compares the pieces' coverage with the whole
// recording, not only with what the socket got.
func (c *pauseCut) push(pcm []byte) (out []byte, dropped int) {
	for _, frame := range asr.Frames(pcm, 100*time.Millisecond, sampleRate) {
		if c.frameSpeaking(frame) {
			out = append(out, c.held...)
			out = append(out, frame...)
			c.held, c.after = nil, 0
			c.heard, c.silent = true, 0
			continue
		}
		c.silent += len(frame)
		if c.after < c.keep {
			c.after += len(frame)
			out = append(out, frame...)
			continue
		}
		c.held = append(c.held, frame...)
		if cut := (len(c.held) - c.preRoll) &^ 1; cut > 0 {
			c.held = c.held[:copy(c.held, c.held[cut:])]
			dropped += cut
		}
	}
	return out, dropped
}

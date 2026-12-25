package omni

import (
	"cmp"
	"context"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

// pauseFinal is the Final of a recording that may be over: it starts when
// the user falls silent (ASRTuning.PauseFinal), before Stop, on all the
// pieces left so far. Stop takes its result when nothing was said since, and
// waits only for what is left of it. When the user speaks on it is given up,
// and the next pause starts another.
type pauseFinal struct {
	end      int // where its audio ends, in bytes of the recording
	cancel   context.CancelFunc
	done     chan struct{} // closed once the fields below are set
	text     string
	language string
	err      error
}

// notePause starts and gives up the Finals of pauses: silent is the audio
// since the speech, in bytes (0: the user speaks). The writer calls it with
// each chunk of audio (s.mu held).
func (s *live) notePause(silent int) {
	wait := s.a.spec.ASR.PauseFinal
	if wait == 0 || s.finished || s.ended || s.req.LiveResult || s.req.NoPauseFinal {
		return
	}
	start, recognising, language := 0, false, s.language
	if s.pc != nil {
		start, recognising = s.pc.done, s.pc.activePieceDone != nil
		language = cmp.Or(s.pc.language, language)
	}
	if silent == 0 {
		s.dropPauseFinal()
	}
	// A piece on its way moves the start: this looks again after it.
	if s.paused != nil || recognising || silent/2 < samplesOf(wait) {
		return
	}
	ctx, cancel := context.WithCancel(s.ctx)
	p := &pauseFinal{end: s.audioStart + len(s.audio), cancel: cancel, done: make(chan struct{})}
	s.paused = p
	go s.runPauseFinal(ctx, p, start, s.audio[start-s.audioStart:], language)
}

// dropPauseFinal gives the pause's Final up (s.mu held).
func (s *live) dropPauseFinal() {
	if s.paused != nil {
		s.paused.cancel()
		s.paused = nil
	}
}

func (s *live) runPauseFinal(ctx context.Context, p *pauseFinal, start int, pcm []byte, language string) {
	defer close(p.done)
	hint := s.language
	if s.a.pinsDetected() {
		hint = language
	}
	known := s.finalPrior(start, hint)
	known.early = true
	p.text, p.language, p.err = s.a.final(ctx, s.l, pcm, hint, s.a.finalBias(s.bias), known)
	if p.err != nil && ctx.Err() == nil {
		s.a.rt.logf("warning", "%s: the Final of a pause failed, Stop runs it again: %v", s.a.spec.ID, p.err)
	}
}

// takePauseFinal is the result of the last pause's Final, after Stop: false
// when there is none, it failed, or there is speech after its audio.
func (s *live) takePauseFinal() (text, language string, ok bool) {
	s.mu.Lock()
	p := s.paused
	s.paused = nil
	var since []byte
	if p != nil {
		since = s.audio[p.end-s.audioStart:]
	}
	s.mu.Unlock()
	if p == nil {
		return "", "", false
	}
	defer p.cancel()
	if len(since) > 0 && !s.a.speechFree(s.ctx, since) {
		return "", "", false
	}
	<-p.done // it ends with s.ctx
	if p.err != nil {
		return "", "", false
	}
	s.a.rt.logf("info", "%s: the Final began in the pause, %v of audio before Stop", s.a.spec.ID, asr.Duration(since, sampleRate).Round(10*time.Millisecond))
	return p.text, p.language, true
}

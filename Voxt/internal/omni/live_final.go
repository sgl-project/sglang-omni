package omni

import (
	"cmp"
	"fmt"
	"slices"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

// finalPass recognises what the pieces left of the recording and ends
// the stream with the result. The Final
// starts at once: the wrap-up (draining the preview's queue and awaiting
// the server's recognition of it) matters only when the stream's text is
// the fallback, so it runs only for Salvage — the Final failed, or it is
// still running when Salvage is asked — not on every Stop. The socket
// stays open while the Final runs, so the tail's segments still arrive.
func (s *live) finalPass() {
	if s.conn != nil {
		defer s.conn.CloseNow()
	}
	start := time.Now()
	language := s.language
	finalBias := s.a.finalBias(s.bias)
	var texts []string
	done, busy := 0, time.Duration(0)
	s.mu.Lock()
	if pc := s.pc; pc != nil {
		if activePieceDone := pc.activePieceDone; activePieceDone != nil {
			s.mu.Unlock()
			<-activePieceDone
			s.mu.Lock()
		}
		done, texts, busy = pc.done, slices.Clone(pc.texts), pc.busy
		if pc.language != "" {
			language = pc.language
		}
	}
	tail := s.audio[done-s.audioStart:]
	s.mu.Unlock()
	pieceDuration := time.Duration(done/2) * time.Second / sampleRate
	tailDuration := asr.Duration(tail, sampleRate)
	text := ""
	var err error
	if len(tail) > 0 && (done == 0 || !s.silentTail(tail)) {
		hint := s.language // a piece's detected language is no hint for Qwen3-ASR (pinsDetected)
		if s.a.pinsDetected() {
			hint = language
		}
		var tailLanguage string
		var ok bool
		if text, tailLanguage, ok = s.takePauseFinal(); !ok {
			text, tailLanguage, err = s.a.final(s.ctx, s.l, tail, hint, finalBias, s.finalPrior(done, hint))
		}
		if err != nil && s.ctx.Err() == nil && !s.l.p.alive() {
			// The server died under the recording (a crash, memory pressure): the remaining audio can run again on a new one.
			if l, aerr := s.a.rt.acquire(s.ctx, s.a.spec, s.a.dir, s.a.draft); aerr == nil {
				s.a.rt.logf("warning", "%s: its server died during the session (%v): the Final runs again on a new one", s.a.spec.ID, err)
				text, tailLanguage, err = s.a.final(s.ctx, l, tail, hint, finalBias, s.finalPrior(done, hint))
				l.release()
			}
		}
		language = cmp.Or(language, tailLanguage)
	}
	took := time.Since(start)
	if err != nil {
		s.mu.Lock()
		s.lateCandidates = false
		s.mu.Unlock()
	}
	s.logFinal(pieceDuration, tailDuration, len(texts), busy, took, err)
	if err != nil {
		if s.ctx.Err() != nil {
			err = asr.NetError(s.ctx, Provider, s.ctx.Err())
		} else {
			// Salvage weighs the preview: deliver the tail still queued
			// for the socket and await its recognition first (bounded,
			// so a stuck server cannot stall the error either).
			s.wrapUpPreview()
		}
		s.end(asr.Event{Kind: asr.EventError, Err: err})
		return
	}
	text = joinParts(append(texts, text))
	res := asr.Result{Text: text, Lang: language, Duration: pieceDuration + tailDuration, Model: s.a.spec.ID, Latency: took}
	s.end(asr.Event{Kind: asr.EventFinal, Text: text, Result: res})
}

// finalPrior is what the session has for the Final of the recording from done,
// where the pieces ended.
func (s *live) finalPrior(done int, hint string) prior {
	s.mu.Lock()
	defer s.mu.Unlock()
	var known prior
	if s.a.spec.Kind == kindQwen3ASR {
		// The server has prefilled the Final's audio, from the last piece
		// on, and its dictionary (recognisePieces).
		known.session = s.session
		if done == 0 {
			preview := s.asm.text()
			known.heard = preview != ""
			if hint != "" {
				known.text = preview
			} else if !s.req.LiveResult {
				// note (chenye): an auto-language Final generates a language
				// header. Let the server propose it with the preview text.
				known.guessAutoLanguage = true
			}
		}
	} else if s.a.spec.Kind == kindMoss && done == 0 {
		if s.a.wantsPlainText() {
			known.text = s.rawAsm.text()
		} else {
			known.text = s.asm.text()
		}
	}
	return known
}

// maxSilentTail is the longest tail after the pieces that is left out when it
// holds no speech, for a model without SkipSpeechFree.
const maxSilentTail = time.Second

// silentTail says whether the tail the pieces left is short and without speech
// (speechFree): the pieces hold the text, and a model writes words for the
// silence. With SkipSpeechFree the Final asks, about a tail of any length.
func (s *live) silentTail(tail []byte) bool {
	return !s.a.spec.ASR.SkipSpeechFree && asr.Duration(tail, sampleRate) <= maxSilentTail && s.a.speechFree(s.ctx, tail)
}

// slowFinal: a Final after Stop this long gets the Mac's memory in its
// log line (a model swapped out recognises several times slower).
const slowFinal = 5 * time.Second

// logFinal logs the Final after Stop: the audio, the pieces recognised
// while it recorded, the rest, and the Mac's memory when it was slow or
// failed.
func (s *live) logFinal(pieceDuration, tailDuration time.Duration, pieces int, busy, took time.Duration, err error) {
	line := fmt.Sprintf("%s: Final of %v of audio", s.a.spec.ID, (pieceDuration + tailDuration).Round(100*time.Millisecond))
	if pieces > 0 {
		line += fmt.Sprintf(": %d pieces while it recorded (%v of audio in %v), the rest (%v)", pieces, pieceDuration.Round(100*time.Millisecond), busy.Round(100*time.Millisecond), tailDuration.Round(100*time.Millisecond))
	}
	level := "info"
	switch {
	case err != nil && s.ctx.Err() != nil:
		level, line = "warning", line+fmt.Sprintf(" stopped after %v", took.Round(time.Millisecond))
	case err != nil:
		level, line = "warning", line+fmt.Sprintf(" failed after %v: %v", took.Round(time.Millisecond), err)
	default:
		line += fmt.Sprintf(" in %v", took.Round(time.Millisecond))
	}
	if err != nil || took > slowFinal {
		line += "; " + memoryNote()
	}
	s.a.rt.logf(level, "%s", line)
}

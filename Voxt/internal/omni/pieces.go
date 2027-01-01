package omni

import (
	"cmp"
	"context"
	"math"
	"slices"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

// pieces is the incremental Final of a long live session (behavior.md
// 3.7a): once the audio passes ASRTuning.PiecesAfter, stretches that
// end in a pause are recognised in the background, each by a Final
// request with the session's language hint and context bias; without a
// hint Qwen3-ASR detects each piece's own language (wall 179: a call that
// mixes languages must not have its later pieces translated into the
// first piece's), others keep the first piece's (pinsDetected). At Finish only the rest is left. Its
// fields are guarded by the live session's mu.
type pieces struct {
	wake   chan struct{} // new audio (cap 1)
	exited chan struct{} // closed when the loop has stopped
	// note (chenye): Finish cancels planning while the session context keeps a claimed piece alive.
	cancelPlanning context.CancelFunc
	// note (chenye): Final joins only the current authoritative piece's transcription.
	activePieceDone chan struct{}
	tuning          ASRTuning // policy for this stream; guarded by live.mu
	policy          uint64    // bumped when a safe late policy change takes effect
	claimed         bool      // a piece has started; its boundaries can no longer change
	// done is the bytes of audio recognised, texts their text in order,
	// language the hint or the first piece's detected language, a later
	// request's hint only when pinsDetected.
	done     int
	texts    []string
	language string
	busy     time.Duration // the time the pieces' requests took
}

// samplesOf is d of audio in samples.
func samplesOf(d time.Duration) int { return int(d.Seconds() * sampleRate) }

// recognisePieces is the loop of s's pieces: on new audio, a piece
// when one is due, until Finish (or a piece failed: the rest waits for
// Finish).
func (s *live) recognisePieces(planningContext context.Context, language string, b bias) {
	pc := s.pc
	defer close(pc.exited)
	looked := 0 // the audio's length at the last look for a pause
	prefillAt := math.MaxInt
	if s.a.spec.Kind == kindMoss {
		prefillAt = (mossWindowBytes + windowSettleBytes) / 2
	}
	var lookedPolicy uint64
	for {
		select {
		case <-pc.wake:
		case <-planningContext.Done():
			return
		}
		s.mu.Lock()
		finished, ended, start, t, policy := s.finished, s.ended, pc.done, pc.tuning, pc.policy
		pending := s.audio[start-s.audioStart:]
		s.mu.Unlock()
		if policy != lookedPolicy {
			looked, lookedPolicy = 0, policy
		}
		total := (start + len(pending)) / 2
		from := start / 2
		if finished || ended || planningContext.Err() != nil {
			return
		}
		if total < samplesOf(t.PiecesAfter) && total >= prefillAt {
			prefillAt = s.prefillWindow(planningContext, pending)
		}
		if total < samplesOf(t.PiecesAfter) || total-from < samplesOf(t.PieceSeconds) || total-looked < sampleRate {
			continue
		}
		looked = total
		cut, ok := s.findCut(planningContext, pending, t)
		if !ok {
			continue
		}
		piece := pending[:cut*2]
		// Asked before the piece is claimed: Stop waits for a claimed piece,
		// and ends the planning.
		speechFree := t.SkipSpeechFree && s.a.speechFree(planningContext, piece)
		s.mu.Lock()
		var activePieceDone chan struct{}
		if s.finished || s.ended || planningContext.Err() != nil {
			s.mu.Unlock()
			return
		} else if pc.policy != policy || pc.done != start {
			s.mu.Unlock()
			continue
		} else {
			activePieceDone = make(chan struct{})
			pc.claimed = true
			pc.activePieceDone = activePieceDone
			s.dropPauseFinal() // it began before the piece
		}
		// Qwen3-ASR's live session decodes the piece with what it holds of
		// the audio, as it does the Final, and its Final then starts after it.
		var known prior
		sessionPiece := s.a.spec.Kind == kindQwen3ASR && s.session != "" && s.preview
		if sessionPiece {
			known.session = s.session
			if start == 0 && language != "" {
				known.text = s.asm.text()
			} else if start == 0 && !s.req.LiveResult {
				known.guessAutoLanguage = true
			}
		}
		s.mu.Unlock()
		end := (start + cut*2) / 2
		begin := time.Now()
		var r finalResult
		var err error
		if speechFree {
			if sessionPiece {
				// The session moves its Final's start to a piece's end when it
				// decodes the piece: one token of it, whose text is not kept.
				req := finalRequest{pcm: piece, language: language, context: b.context, prompt: b.prompt, maxTokens: 1,
					layout: t.AudioLayout, known: prior{session: s.session}, pieceEnd: end}
				_, err = transcribe(s.ctx, s.l, req, s.a.rt.cfg.StallTimeout)
			}
		} else if sessionPiece {
			req := finalRequest{pcm: piece, language: language, context: b.context, prompt: b.prompt,
				maxTokens: t.tokenBudget(asr.Duration(piece, sampleRate)), layout: t.AudioLayout, known: known, pieceEnd: end}
			r, err = transcribe(s.ctx, s.l, req, s.a.rt.cfg.StallTimeout)
			if err == nil {
				text, trimErr := s.a.trimEcho(s.ctx, s.l, req, s.a.plainText(r.text), r.length, b.terms)
				if trimErr != nil {
					err = trimErr
				} else {
					r.text = text
				}
			}
		} else if sent, ok := s.a.speechOnly(s.ctx, piece); ok {
			padded := padPiece(sent, &t)
			req := finalRequest{pcm: padded, language: language, context: s.a.contextFor(b.context, padded), prompt: b.prompt,
				maxTokens: t.tokenBudget(asr.Duration(sent, sampleRate)), layout: t.AudioLayout, independentChunks: s.a.wantsPlainText()}
			r, err = transcribe(s.ctx, s.l, req, s.a.rt.cfg.StallTimeout)
			if err == nil {
				text, trimErr := s.a.trimEcho(s.ctx, s.l, req, s.a.plainText(r.text), r.length, b.terms)
				if trimErr != nil {
					err = trimErr
				} else {
					r.text = text
				}
			}
		}
		took := time.Since(begin)
		if err != nil {
			s.mu.Lock()
			close(activePieceDone)
			pc.activePieceDone = nil
			s.mu.Unlock()
			if s.ctx.Err() == nil {
				s.a.rt.logf("warning", "%s: a piece of the recording failed after %v, the rest waits for Stop: %v", s.a.spec.ID, took.Round(time.Millisecond), err)
			}
			return
		}
		if language == "" && s.a.pinsDetected() {
			language = r.language
		}
		s.mu.Lock()
		pc.done += len(piece)
		committed := pc.done - s.audioStart
		if tail := s.audio[committed:]; committed >= len(tail) {
			// Copy at most as many bytes as we release. Readers may
			// still hold snapshots of the old backing array.
			s.audio = append([]byte(nil), tail...)
			s.audioStart = pc.done
		}
		pc.texts = append(pc.texts, r.text)
		if pc.language == "" {
			pc.language = cmp.Or(language, r.language)
		}
		pc.busy += took
		n := len(pc.texts)
		close(activePieceDone)
		pc.activePieceDone = nil
		// The text so far is final: the session can start its clean-up of
		// it instead of waiting for Stop (the Final repeats it as its prefix).
		// Duration is the audio it covers, from the stream's start.
		s.emit(asr.Event{Kind: asr.EventPiece, Text: joinParts(pc.texts), Result: asr.Result{Duration: time.Duration(pc.done/2) * time.Second / sampleRate}})
		s.mu.Unlock()
		looked = 0
		select { // the rest may hold another piece already
		case pc.wake <- struct{}{}:
		default:
		}
		s.a.rt.logf("info", "%s: piece %d of the recording, %v of audio from %v, in %v", s.a.spec.ID, n,
			asr.Duration(piece, sampleRate).Round(10*time.Millisecond), (time.Duration(from) * time.Second / sampleRate).Round(10*time.Millisecond), took.Round(time.Millisecond))
	}
}

// mossWindowBytes is the audio MOSS encodes at once, 30 s: what comes later
// changes nothing in a whole window, nor in the prompt up to its end.
const mossWindowBytes = 30 * sampleRate * 2

// windowSettleBytes is the speech after a window that makes the window final:
// the end of the audio so far is kept as a recording's end (vad.Params.TailMS),
// and a pause there is not yet known to be long.
const windowSettleBytes = sampleRate / 2 * 2

// prefillWindow has the server encode and prefill the first window of the
// speech in audio, the recording so far, while the user still speaks: about
// 0.55 s of an M4 Air's GPU that the Final then does not take after Stop. The
// Final sends all of its audio, and the server compares: with any other first
// window it starts from the beginning. It returns the audio's length in samples
// to try again at, while there is not enough speech.
func (s *live) prefillWindow(planningContext context.Context, audio []byte) int {
	speech, _ := s.a.speechOnly(planningContext, audio)
	if missing := mossWindowBytes + windowSettleBytes - len(speech); missing > 0 {
		return (len(audio) + missing) / 2
	}
	if planningContext.Err() != nil {
		return math.MaxInt
	}
	begin := time.Now()
	// A server without prefill_only writes the one token.
	req := finalRequest{pcm: speech[:mossWindowBytes], context: s.bias.context, maxTokens: 1, prefillOnly: true}
	// Not planningContext: a request that Stop finds running is work the Final
	// waits for in the server's queue, and needs.
	if _, err := transcribe(s.ctx, s.l, req, s.a.rt.cfg.StallTimeout); err == nil {
		s.a.rt.logf("info", "%s: the first window of the recording, at %v of audio, in %v", s.a.spec.ID,
			asr.Duration(audio, sampleRate).Round(10*time.Millisecond), time.Since(begin).Round(time.Millisecond))
	} else if s.ctx.Err() == nil {
		s.a.rt.logf("warning", "%s: the first window of the recording waits for Stop: %v", s.a.spec.ID, err)
	}
	return math.MaxInt
}

// earlyPieces is Qwen3-ASR's policy when the session works on the pieces
// while it records (asr.StreamRequest.EarlyPieces): the first at 20 s.
var earlyPieces = Pieces{After: 20 * time.Second, Min: 10 * time.Second, Target: 15 * time.Second, Max: 25 * time.Second}

// earlyFor is earlyPieces with the user's Early* fields (zero keeps
// earlyPieces'; a range upside down keeps its range).
func earlyFor(p asr.PieceTuning) Pieces {
	e := earlyPieces
	if p.EarlyAfter > 0 {
		e.After = p.EarlyAfter
	}
	lo, hi := e.Min, e.Max
	if p.EarlyMin > 0 {
		lo = p.EarlyMin
	}
	if p.EarlyMax > 0 {
		hi = p.EarlyMax
	}
	if lo < hi {
		e.Min, e.Max = lo, hi
	}
	return e
}

// padPiece pads a piece shorter than the policy's shortest chunk with
// silence.
func padPiece(pcm []byte, t *ASRTuning) []byte {
	if short := samplesOf(time.Duration(t.MinChunkSeconds*float64(time.Second))) - len(pcm)/2; short > 0 {
		return append(slices.Clip(pcm), make([]byte, short*2)...)
	}
	return pcm
}

// findCut is where the next piece of pending (the audio not yet
// recognised, PCM16) ends, in samples (vad.PieceEnd); the speech in it is
// Silero's, unknown without it or when it fails. False: wait for more
// audio.
func (s *live) findCut(planningContext context.Context, pending []byte, t ASRTuning) (int, bool) {
	from, to := samplesOf(t.PieceMin), min(len(pending)/2, samplesOf(t.PieceMax))
	if to <= from {
		return 0, false
	}
	speech := []vad.Segment{{Start: 0, End: to - from}}
	if s.a.vad != nil {
		vadContext, cancel := context.WithTimeout(planningContext, 15*time.Second)
		segs, err := s.a.vad.Speech(vadContext, pending[from*2:to*2], sampleRate)
		cancel()
		if err == nil {
			speech = segs
		} else if planningContext.Err() != nil {
			return 0, false
		} else {
			s.a.rt.logf("warning", "%s: looking for a pause to cut the recording at: %v", s.a.spec.ID, err)
		}
	}
	return vad.PieceEnd(pending, speech, from, samplesOf(t.PieceMax), samplesOf(t.PauseMin), samplesOf(t.CutWindow))
}

// EnableEarlyPieces changes only this stream's policy. It can shorten the
// schedule only before a piece has been claimed; later readiness keeps the
// established segmentation, including when the user has stopped sending audio.
func (s *live) EnableEarlyPieces() bool {
	if s.a.spec.Kind != kindQwen3ASR || s.req.LiveResult && s.conn != nil || s.pc == nil {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.finished || s.ended {
		return false
	}
	early := earlyFor(s.req.PieceTuning)
	if s.pc.tuning.PiecesAfter <= early.After {
		return true
	}
	if s.pc.claimed || s.pc.done != 0 || len(s.pc.texts) != 0 {
		return false
	}
	t := s.pc.tuning
	t.PiecesAfter, t.PieceMin, t.PieceSeconds, t.PieceMax = early.After, early.Min, early.Target, early.Max
	s.pc.tuning = t
	s.pc.policy++
	select {
	case s.pc.wake <- struct{}{}:
	default:
	}
	return true
}

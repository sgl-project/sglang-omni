package omni

import (
	"context"
	"slices"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

// previewVAD tracks speech incrementally over s.audio via one Silero
// ModelStream so each preview tick only scores the newly arrived audio rather
// than re-sending the whole growing tail over HTTP.
type previewVAD struct {
	a      *ASR
	ms     vad.ModelStream
	tried  bool
	broken bool
	start  int // absolute byte offset of the first sample fed to this VAD stream
	fed    int // absolute byte offset through which this VAD stream has been fed
	chunk  int
	thr    float64
	speech []bool
}

func (p *previewVAD) close() {
	if p.ms != nil {
		p.ms.Close()
		p.ms = nil
	}
}

func (p *previewVAD) filter(ctx context.Context, audio []byte, audioStart, done int) ([]byte, bool) {
	shown := audioStart + len(audio)
	tail := audio[done-audioStart:]
	if !p.a.spec.ASR.SpeechOnly || p.a.vad == nil {
		return tail, true
	}
	if p.fed < audioStart && !p.broken {
		// A cut can discard PCM the VAD never saw. Reopening costs a Silero
		// connection, only when compaction overtakes the preview.
		p.close()
		p.tried = false
		p.start, p.fed = audioStart, audioStart
		p.speech = nil
	}
	if !p.tried {
		p.tried = true
		ms, err := p.a.vad.Open(ctx)
		if err != nil {
			p.broken = true
			if ctx.Err() == nil {
				p.a.rt.logf("warning", "%s: opening voice activity stream for preview: %v", p.a.spec.ID, err)
			}
		} else {
			p.ms = ms
			p.chunk = ms.Chunk()
			p.thr = ms.Threshold()
		}
	}
	if p.broken || p.ms == nil {
		return p.a.speechOnly(ctx, tail)
	}
	if shown > p.fed {
		probs, err := p.ms.Feed(audio[p.fed-audioStart:])
		if err != nil {
			p.broken = true
			p.close()
			if ctx.Err() == nil {
				p.a.rt.logf("warning", "%s: voice activity stream for preview: %v", p.a.spec.ID, err)
			}
			return p.a.speechOnly(ctx, tail)
		}
		for _, prob := range probs {
			p.speech = append(p.speech, prob >= p.thr)
		}
		p.fed = shown
	}
	segs := speechSegmentsFromChunks(p.speech, p.chunk, (done-p.start)/2, (shown-p.start)/2, *p.a.vad.spec.VAD)
	if len(segs) == 0 {
		return nil, false
	}
	compacted := vad.Compact(tail, sampleRate, vad.Analysis{Segments: segs, Speech: true}, vad.Params{})
	return compacted.PCM, true
}

// speechSegmentsFromChunks converts per-chunk Silero speech flags into tail-relative
// segments for [startSample, endSample), applying MinSilence, MinSpeech, and SpeechPad.
func speechSegmentsFromChunks(speech []bool, chunkSamples, startSample, endSample int, t VADTuning) []vad.Segment {
	total := endSample - startSample
	if total <= 0 || chunkSamples <= 0 || len(speech) == 0 {
		return nil
	}
	first := startSample / chunkSamples
	last := min((endSample+chunkSamples-1)/chunkSamples, len(speech))
	if first >= last {
		return nil
	}
	minSil := samplesOf(t.MinSilence)
	minSp := samplesOf(t.MinSpeech)
	pad := samplesOf(t.SpeechPad)

	var raw []vad.Segment
	in := false
	var cur vad.Segment
	for i := first; i < last; i++ {
		if !speech[i] {
			if in {
				raw = append(raw, cur)
				in = false
			}
			continue
		}
		s := max(i*chunkSamples-startSample, 0)
		e := min((i+1)*chunkSamples-startSample, total)
		if e <= s {
			continue
		}
		if !in {
			cur = vad.Segment{Start: s, End: e}
			in = true
		} else {
			cur.End = e
		}
	}
	if in {
		raw = append(raw, cur)
	}
	if len(raw) == 0 {
		return nil
	}
	merged := raw[:1]
	for _, seg := range raw[1:] {
		prev := &merged[len(merged)-1]
		if seg.Start-prev.End < minSil {
			prev.End = seg.End
		} else {
			merged = append(merged, seg)
		}
	}
	var out []vad.Segment
	for _, seg := range merged {
		if seg.End-seg.Start < minSp {
			continue
		}
		s := max(seg.Start-pad, 0)
		e := min(seg.End+pad, total)
		if len(out) > 0 && s <= out[len(out)-1].End {
			out[len(out)-1].End = max(out[len(out)-1].End, e)
		} else {
			out = append(out, vad.Segment{Start: s, End: e})
		}
	}
	return out
}

// previewBatch is the live text of a model without a realtime API (Voxt
// 1.x's batch preview): once ASRTuning.DecodeInterval of new audio came,
// a Final request over the audio no piece holds yet, its text after the
// pieces'. The requests take turns with the pieces' on the one server, so
// a slow model previews less often. A request that fails stops the
// preview; the Final still runs at Finish.
func (s *live) previewBatch(ctx context.Context) {
	pv := previewVAD{a: s.a}
	defer pv.close()
	t := s.a.spec.ASR
	step := samplesOf(t.DecodeInterval) * 2
	shown := 0 // the audio's bytes at the last preview
	for {
		select {
		case <-s.tick:
		case <-ctx.Done():
			return
		}
		s.mu.Lock()
		finished, language, done := s.finished, s.language, 0
		var texts []string
		if pc := s.pc; pc != nil {
			done, texts = pc.done, slices.Clone(pc.texts)
			if pc.language != "" && s.a.pinsDetected() {
				language = pc.language
			}
		}
		audio, audioStart := s.audio, s.audioStart
		total := audioStart + len(audio)
		s.mu.Unlock()
		if finished {
			return
		}
		if total-shown < step || total-done < step {
			continue
		}
		shown = total
		sent, ok := pv.filter(ctx, audio, audioStart, done)
		if !ok {
			s.mu.Lock()
			if !s.finished {
				s.previewed = shown
				if stable := joinParts(texts); stable != "" || s.asm.text() != "" {
					if text, changed := s.asm.apply(0, 0, stable, false); changed {
						s.emit(asr.Event{Kind: asr.EventPartial, Text: text})
					}
				}
			}
			s.mu.Unlock()
			continue
		}
		req := finalRequest{pcm: padPiece(sent, t), language: language, context: s.bias.context,
			maxTokens: t.tokenBudget(asr.Duration(sent, sampleRate)), layout: t.AudioLayout, preview: true}
		r, err := transcribe(ctx, s.l, req, s.a.rt.cfg.StallTimeout)
		if err != nil {
			if ctx.Err() == nil {
				s.a.rt.logf("warning", "%s: live preview stopped: %v", s.a.spec.ID, err)
			}
			return
		}
		s.mu.Lock()
		if !s.finished {
			if text, ok := s.asm.apply(0, 0, joinParts(append(texts, s.a.plainText(r.text))), false); ok {
				s.previewed = shown
				s.emit(asr.Event{Kind: asr.EventPartial, Text: text})
			}
		}
		s.mu.Unlock()
	}
}

package meeting

import (
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

// Chunk is a slice of PCM16 samples to send through file-mode ASR.
type Chunk struct {
	Start, End int // half-open sample indices
}

// ChunkParams tunes PlanChunks (design C1 §4.7).
type ChunkParams struct {
	Rate        int
	MaxDur      time.Duration
	MinDur      time.Duration
	PauseMin    time.Duration
	Pad         time.Duration
	HardOverlap time.Duration
	CapMaxDur   time.Duration // remote ASR cap; 0 uses MaxDur only
}

// DefaultChunkParams matches the approved design defaults.
func DefaultChunkParams() ChunkParams {
	return ChunkParams{
		Rate: asr.SampleRate,
		// Every request carries a fixed latency floor, so a short cap taxes
		// pause-poor meetings once per cap; 60 s stays under the runtime's
		// own per-request limit while merging most capped chunks.
		MaxDur:      60 * time.Second,
		MinDur:      600 * time.Millisecond,
		PauseMin:    850 * time.Millisecond,
		Pad:         120 * time.Millisecond,
		HardOverlap: time.Second,
	}
}

func (p ChunkParams) rate() int {
	if p.Rate > 0 {
		return p.Rate
	}
	return asr.SampleRate
}

func (p ChunkParams) maxSamples() int {
	d := p.MaxDur
	if p.CapMaxDur > 0 && p.CapMaxDur < d {
		d = p.CapMaxDur
	}
	if d <= 0 {
		d = 22 * time.Second
	}
	return int(d.Seconds()*float64(p.rate()) + 0.999)
}

func (p ChunkParams) minSamples() int {
	d := p.MinDur
	if d <= 0 {
		d = 600 * time.Millisecond
	}
	return int(d.Seconds() * float64(p.rate()))
}

func (p ChunkParams) pauseSamples() int {
	d := p.PauseMin
	if d <= 0 {
		d = 850 * time.Millisecond
	}
	return int(d.Seconds() * float64(p.rate()))
}

func (p ChunkParams) padSamples() int {
	d := p.Pad
	if d <= 0 {
		d = 120 * time.Millisecond
	}
	return int(d.Seconds() * float64(p.rate()))
}

func (p ChunkParams) overlapSamples() int {
	d := p.HardOverlap
	if d <= 0 {
		d = time.Second
	}
	return int(d.Seconds() * float64(p.rate()))
}

// PlanChunks splits speech regions into ASR-sized chunks with padding and overlap.
func PlanChunks(speech []vad.Segment, totalSamples int, p ChunkParams) []Chunk {
	return planChunks(speech, totalSamples, p, nil)
}

type pauseFinder func(from, limit int) (int, bool)

func planChunks(speech []vad.Segment, totalSamples int, p ChunkParams, pause pauseFinder) []Chunk {
	if len(speech) == 0 || totalSamples <= 0 {
		return nil
	}
	segs := append([]vad.Segment(nil), speech...)
	max := p.maxSamples()
	if max <= 0 {
		return nil
	}
	var out []Chunk
	for i := 0; i < len(segs); {
		spanStart := segs[i].Start
		spanEnd := segs[i].End
		j := i + 1
		for j < len(segs) && segs[j].Start-spanEnd <= p.pauseSamples() {
			spanEnd = segs[j].End
			j++
		}
		out = append(out, splitSpan(segs[i:j], spanStart, spanEnd, totalSamples, p, pause)...)
		i = j
	}
	out = mergeShortChunks(out, p.minSamples())
	return out
}

func splitSpan(parts []vad.Segment, spanStart, spanEnd, total int, p ChunkParams, pause pauseFinder) []Chunk {
	max := p.maxSamples()
	var out []Chunk
	cur := spanStart
	for cur < spanEnd {
		lim := cur + max
		if lim >= spanEnd {
			out = append(out, clampChunk(cur, spanEnd, total, p))
			break
		}
		cut, hard := pickCut(parts, cur, lim, p.pauseSamples())
		if hard && pause != nil {
			if at, ok := pause(cur, lim); ok {
				cut, hard = at, false
			}
		}
		if cut <= cur {
			cut = lim
			hard = true
		}
		out = append(out, clampChunk(cur, cut, total, p))
		if hard {
			cur = cut - p.overlapSamples()
		} else {
			cur = cut
		}
		if cur < spanStart {
			cur = spanStart
		}
	}
	return out
}

func pickCut(parts []vad.Segment, from, lim, pauseMin int) (cut int, hard bool) {
	best := -1
	for k := 0; k+1 < len(parts); k++ {
		gapStart := parts[k].End
		gapEnd := parts[k+1].Start
		if gapEnd <= from || gapStart >= lim {
			continue
		}
		gap := gapEnd - gapStart
		if gap >= pauseMin && gapStart > best && gapStart <= lim {
			best = gapStart + gap/2
		}
	}
	if best > from && best <= lim {
		return best, false
	}
	return lim, true
}

func clampChunk(start, end, total int, p ChunkParams) Chunk {
	pad := p.padSamples()
	s := max(0, start-pad)
	e := min(total, end+pad)
	if e <= s {
		e = min(total, s+1)
	}
	return Chunk{Start: s, End: e}
}

func mergeShortChunks(in []Chunk, minSamples int) []Chunk {
	if len(in) <= 1 || minSamples <= 0 {
		return in
	}
	out := make([]Chunk, 0, len(in))
	for _, c := range in {
		if len(out) == 0 {
			out = append(out, c)
			continue
		}
		if c.End-c.Start >= minSamples {
			out = append(out, c)
			continue
		}
		prev := &out[len(out)-1]
		prev.End = max(prev.End, c.End)
	}
	if len(out) <= 1 {
		return out
	}
	// merge trailing short chunk into previous
	last := out[len(out)-1]
	if last.End-last.Start < minSamples {
		prev := &out[len(out)-2]
		prev.End = max(prev.End, last.End)
		return out[:len(out)-1]
	}
	return out
}

// DedupeOverlapText trims duplicated words where hard-cut chunks overlapped in time.
func DedupeOverlapText(prev, next string) string {
	if prev == "" || next == "" {
		return next
	}
	wordsP := splitWords(prev)
	wordsN := splitWords(next)
	maxK := min(len(wordsP), len(wordsN))
	for k := maxK; k > 0; k-- {
		if joinWords(wordsP[len(wordsP)-k:]) == joinWords(wordsN[:k]) {
			return joinWords(wordsN[k:])
		}
	}
	return next
}

func splitWords(s string) []string {
	var out []string
	cur := ""
	for _, r := range s {
		if r == ' ' || r == '\t' || r == '\n' {
			if cur != "" {
				out = append(out, cur)
				cur = ""
			}
			continue
		}
		cur += string(r)
	}
	if cur != "" {
		out = append(out, cur)
	}
	return out
}

func joinWords(w []string) string {
	if len(w) == 0 {
		return ""
	}
	s := w[0]
	for _, x := range w[1:] {
		s += " " + x
	}
	return s
}

// nextPiece is where the piece of a track starting at sample cur ends:
// the speech left, once it fits in Max, is the last piece; else where
// dictation ends a live recording's next piece (vad.PieceEnd). pcm is the
// track (PCM16), speech its speech.
func nextPiece(pcm []byte, speech []vad.Segment, cur int, pc asr.Pieces, p ChunkParams) int {
	samples := func(d time.Duration) int { return int(int64(d) * int64(p.rate()) / int64(time.Second)) }
	lo, hi, total := samples(pc.Min), samples(pc.Max), len(pcm)/2
	if len(speech) > 0 && speech[len(speech)-1].End <= cur+hi {
		return speech[len(speech)-1].End
	}
	to := min(total, cur+hi)
	var window []vad.Segment
	for _, s := range speech {
		if s.Start >= to {
			break
		}
		if s.End > cur+lo {
			window = append(window, vad.Segment{Start: max(s.Start, cur+lo) - cur - lo, End: min(s.End, to) - cur - lo})
		}
	}
	if at, ok := vad.PieceEnd(pcm[cur*2:], window, lo, hi, samples(pc.PauseMin), samples(pc.Window)); ok {
		return cur + at
	}
	return total
}

// pieceRule is pc with Max no longer than the model's own limit
// (CapMaxDur), and whether it can cut at all: Min above zero and below
// Max.
func pieceRule(pc asr.Pieces, p ChunkParams) (asr.Pieces, bool) {
	if p.CapMaxDur > 0 {
		pc.Max = min(pc.Max, p.CapMaxDur)
	}
	return pc, pc.Min > 0 && pc.Max > pc.Min
}

// planPieces cuts a track (pcm, PCM16) from sample start as dictation
// cuts a long recording (nextPiece); the silence between pieces is left
// out.
func planPieces(pcm []byte, speech []vad.Segment, start int, pc asr.Pieces, p ChunkParams) []Chunk {
	total := len(pcm) / 2
	pc, ok := pieceRule(pc, p)
	if !ok {
		return PlanChunks(speech, total, p)
	}
	var out []Chunk
	cur := start
	for i := 0; i < len(speech); {
		for i < len(speech) && speech[i].End <= cur {
			i++
		}
		if i == len(speech) {
			break
		}
		cur = max(cur, speech[i].Start)
		cut := nextPiece(pcm, speech[i:], cur, pc, p)
		out = append(out, clampChunk(cur, cut, total, p))
		cur = cut
	}
	return out
}

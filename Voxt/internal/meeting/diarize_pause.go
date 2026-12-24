package meeting

import (
	"slices"
	"sort"

	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

func diarizeChunks(pcm []byte, speech []vad.Segment, rate int, independent bool) []Chunk {
	p := DefaultChunkParams()
	p.Rate = rate
	// Pack short pauses into the same request. Starting a new request
	// at every pause is costly on a pause-rich track.
	p.MaxDur, p.PauseMin = diarizeChunkMax, diarizeChunkMax
	if !independent {
		return PlanChunks(speech, len(pcm)/2, p)
	}
	target := p.maxSamples()
	p.MaxDur += independentGrace
	return planChunks(speech, len(pcm)/2, p, func(from, limit int) (int, bool) {
		// Keep a clean early break if available. Otherwise let the current
		// turn continue into the grace period before resorting to overlap.
		goal := from + target
		start := max(from, goal-10*rate)
		if at, ok := quietBoundary(pcm, speech, rate, start, goal); ok {
			return at, true
		}
		// Include pauses straddling the target in the second search.
		return quietBoundary(pcm, speech, rate, goal-2*rate/5, limit)
	})
}

// quietBoundary searches a bounded interval. VAD can miss a
// soft voice, so check that the gap really contains 400 ms of quiet PCM.
// At the midpoint both 120 ms of padding fit inside the pause.
func quietBoundary(pcm []byte, speech []vad.Segment, rate, start, limit int) (int, bool) {
	frame := rate / 50 // 20 ms
	if frame <= 0 || limit > len(pcm)/2 {
		return 0, false
	}
	i := sort.Search(len(speech), func(i int) bool { return speech[i].Start > start })
	// Reject any 20 ms frame louder than -42 dBFS. Prefer the quietest
	// interval, breaking ties toward the limit to keep requests packed.
	best, bestPeak := 0, -42.0
	for ; i > 0 && i < len(speech) && speech[i-1].End < limit; i++ {
		lo, hi := max(start, speech[i-1].End), min(limit, speech[i].Start)
		var levels [20]float64
		for j, at := 0, lo; at+frame <= hi; j, at = j+1, at+frame {
			levels[j%len(levels)] = vad.LevelDB(pcm[2*at : 2*(at+frame)])
			if j+1 < len(levels) {
				continue
			}
			peak := slices.Max(levels[:])
			if peak <= bestPeak {
				best, bestPeak = at+frame-len(levels)/2*frame, peak
			}
		}
	}
	return best, best != 0
}

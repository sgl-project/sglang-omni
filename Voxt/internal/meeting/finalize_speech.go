package meeting

import (
	"cmp"
	"context"
	"os"
	"slices"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

// trackSpeech is where a track speaks, found before any of it is
// recognised; nil for a track with no file or no audio.
type trackSpeech struct {
	speech  []vad.Segment
	samples int // of speech: the track's weight in the progress
	kept    []Segment
	model   vad.Model
}

// findTrackSpeech finds where track src speaks. The pieces recognised while the track recorded need no second look: only
// the rest is scanned (live.scanFrom), which keeps an hour's meeting from
// waiting seconds on its whole recording.
func findTrackSpeech(ctx context.Context, cfg Config, dir string, src Source, live *livePieces) (*trackSpeech, error) {
	pcm, rate, err := readTrackPCM(cfg, trackPath(dir, src))
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	if len(pcm) < 2 {
		return nil, nil
	}
	var ta TrackASR
	if cfg.ASR != nil {
		if ta, err = cfg.ASR(ctx, src); err != nil {
			return nil, err
		}
	}
	vadModel := cfg.VAD
	if vadModel == nil {
		vadModel = ta.VADModel
	}
	if ta.OwnVAD {
		vadModel = nil // cut by energy; the recogniser runs its own Silero, so no GPU VAD starts
	}
	regions := func(from, to int) []vad.Segment {
		segs, _ := speechRegions(ctx, pcm[from*2:to*2], rate, vadModel) // it falls back to energy, never fails
		for i := range segs {
			segs[i].Start += from
			segs[i].End += from
		}
		return segs
	}
	total := len(pcm) / 2
	from := min(live.scanFrom(src, func(a, b int) bool { return len(regions(min(a, total), min(b, total))) > 0 }), total)
	speech := regions(from, total)
	ts := &trackSpeech{speech: speech, model: vadModel}
	for _, s := range speech {
		ts.samples += s.End - s.Start
	}
	return ts, nil
}

func bySegmentStart(a, b Segment) int { return cmp.Compare(a.Start, b.Start) }

// A single ASR response may straddle a translated caption and a new reply.
// Decode just the missing audio: the words cannot be split by timestamp.
func (ts *trackSpeech) recoverLiveGaps(ctx context.Context, final []Segment, ta TrackASR, pcm []byte, p ChunkParams, progress func(float64)) ([]Segment, error) {
	covered := append(slices.Clone(ts.kept), uncoveredTurns(ts.kept, slices.Clone(final))...)
	slices.SortFunc(covered, bySegmentStart)
	speech := ts.speech
	sample := func(d time.Duration) int {
		return min(len(pcm)/2, max(0, int(d.Milliseconds()*int64(p.Rate)/1000)))
	}
	file, req := finalRequest(ta, p.Rate)
	from := 0
	for i := 0; i <= len(covered); i++ {
		to := len(pcm) / 2
		if i < len(covered) {
			to = sample(covered[i].Start)
		}
		for len(speech) > 0 && speech[0].End <= from {
			speech = speech[1:]
		}
		if from < to && len(speech) > 0 && speech[0].Start < to {
			// Recheck in isolation: VAD padding from a neighboring caption
			// can extend into silence and must not trigger a retry.
			audio := pcm[from*2 : to*2]
			gap, _ := speechRegions(ctx, audio, p.Rate, ts.model)
			chunks := planPieces(audio, gap, 0, ta.Pieces, p)
			for j := range chunks {
				chunks[j].Start += from
				chunks[j].End += from
			}
			extra, err := transcribeChunks(ctx, SourceSystem, file, req, p.Rate, pcm, chunks, nil)
			if err != nil {
				return nil, err
			}
			if len(extra) != len(chunks) {
				return nil, ErrFinalizeRetry
			}
			final = append(final, extra...)
		}
		if progress != nil && (from < to || i == len(covered)) {
			progress(float64(max(from, to)) / float64(len(pcm)/2))
		}
		if i < len(covered) {
			from = max(from, sample(covered[i].End))
		}
	}
	return final, nil
}

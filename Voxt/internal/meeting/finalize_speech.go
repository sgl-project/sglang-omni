package meeting

import (
	"context"
	"os"

	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

// trackSpeech is where a track speaks, found before any of it is
// recognised; nil for a track with no file or no audio.
type trackSpeech struct {
	speech  []vad.Segment
	samples int // of speech: the track's weight in the progress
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
	vadModel := cfg.VAD
	if vadModel == nil && cfg.ASR != nil {
		ta, err := cfg.ASR(ctx, src)
		if err != nil {
			return nil, err
		}
		vadModel = ta.VADModel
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
	ts := &trackSpeech{speech: speech}
	for _, s := range speech {
		ts.samples += s.End - s.Start
	}
	return ts, nil
}

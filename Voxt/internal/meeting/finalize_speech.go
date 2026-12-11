package meeting

import (
	"bytes"
	"context"
	"os"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

const (
	vadWindowBatch  = 10 * time.Minute
	vadOverlapBatch = time.Second
)

// trackSpeech is where a track speaks, found before any of it is
// recognised; nil for a track with no file or no audio.
type trackSpeech struct {
	speech      []vad.Segment
	samples     int // of speech: the track's weight in the progress
	scannedFrom int // samples already recognised while recording
	silent      bool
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
	ts := &trackSpeech{
		speech: speech, scannedFrom: from,
		silent: src == SourceSystem && len(bytes.Trim(pcm, "\x00")) == 0,
	}
	for _, s := range speech {
		ts.samples += s.End - s.Start
	}
	return ts, nil
}

func speechRegions(ctx context.Context, pcm []byte, rate int, model vad.Model) ([]vad.Segment, error) {
	if rate <= 0 {
		rate = asr.SampleRate
	}
	samples := len(pcm) / 2
	win := int(vadWindowBatch.Seconds() * float64(rate))
	if model != nil && samples <= win {
		segs, err := model.Speech(ctx, pcm, rate)
		if err == nil {
			return segs, nil
		}
	}
	return batchedSpeechRegions(ctx, pcm, rate, model), nil
}

func batchedSpeechRegions(ctx context.Context, pcm []byte, rate int, model vad.Model) []vad.Segment {
	win := int(vadWindowBatch.Seconds() * float64(rate))
	ovl := int(vadOverlapBatch.Seconds() * float64(rate))
	samples := len(pcm) / 2
	var merged vad.Analysis
	for start := 0; start < samples; {
		end := min(start+win, samples)
		chunk := pcm[start*2 : end*2]
		var part vad.Analysis
		usedModel := false
		if model != nil {
			if segs, err := model.Speech(ctx, chunk, rate); err == nil {
				usedModel = true
				if len(segs) > 0 {
					energy := vad.Analyze(chunk, rate, vad.Defaults())
					part = vad.FromSegments(segs, end-start, energy)
				}
			}
		}
		if !usedModel {
			part = vad.Analyze(chunk, rate, vad.Defaults())
		}
		for i := range part.Segments {
			part.Segments[i].Start += start
			part.Segments[i].End += start
		}
		merged = vad.Merge(merged, part)
		if end >= samples {
			break
		}
		start = max(end-ovl, start+1)
	}
	return merged.Segments
}

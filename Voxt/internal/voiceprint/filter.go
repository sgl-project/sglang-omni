package voiceprint

import (
	"context"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

const (
	filterMergeGapMS     = 350
	filterMinWinMS       = 450
	filterSplitTurnMS    = 3600
	filterWindowMS       = 2400
	filterHopMS          = 1200
	filterTailMinMS      = 600
	filterTinyAttachMS   = 500
	filterEdgePadMS      = 80
	filterFadeMS         = 6
	filterCutSilenceMS   = 160
	filterWindowRelax    = 0.10
	filterShortClipRelax = 0.05
)

// FilterResult is the outcome of segment-level owner speech filtering.
type FilterResult struct {
	Matched         bool
	Filtered        bool
	PCM             []byte
	Score           float64
	BestScore       float64
	MinScore        float64
	Threshold       float64
	KeptSegments    int
	DroppedSegments int
	KeptDuration    time.Duration
	DroppedDuration time.Duration
}

type scoredWindow struct {
	span  sampleSpan
	score float64
	keep  bool
}

// FilterOwnerPCM scores voiced segments against the enrolled owner profile and
// excises non-owner speech segments instead of discarding the entire recording.
// When all voiced segments belong to the owner, Filtered is false and the
// caller may keep its live streaming transcript with zero extra ASR latency.
func FilterOwnerPCM(ctx context.Context, enc Encoder, p Profile, pcm []byte, threshold float64) (FilterResult, error) {
	if !p.Valid() {
		return FilterResult{}, ErrNotEnrolled
	}
	if len(pcm) < 2 {
		return FilterResult{Threshold: ClampThreshold(threshold)}, ErrTooShort
	}
	pcm = pcm[:len(pcm)&^1]
	th := ClampThreshold(threshold)
	totalSamples := len(pcm) / 2

	analysis := vad.Analyze(pcm, SampleRate, vad.Defaults())
	turns := mergeSpeechTurns(analysis.Segments, totalSamples, msToSamples(filterMergeGapMS))

	windows, tinyFragments := buildScoringWindows(turns)
	if len(windows) <= 1 {
		res, err := VerifyPCM(ctx, enc, p, pcm, th)
		if err != nil {
			return FilterResult{Threshold: th}, err
		}
		matched := res.Matched
		if !matched && res.SpeechDuration < 2500*time.Millisecond {
			shortTh := max(MinThreshold, th-filterShortClipRelax)
			matched = res.Score >= shortTh
		}
		return FilterResult{
			Matched:         matched,
			Filtered:        false,
			Score:           res.Score,
			BestScore:       res.Score,
			MinScore:        res.Score,
			Threshold:       th,
			KeptSegments:    boolInt(matched),
			DroppedSegments: boolInt(!matched),
			KeptDuration:    durIf(matched, res.SpeechDuration),
			DroppedDuration: durIf(!matched, res.SpeechDuration),
		}, nil
	}

	winTh := max(MinThreshold, th-filterWindowRelax)
	scored := make([]scoredWindow, 0, len(windows))
	bestScore := -1.0
	minScore := 2.0
	keptWins := 0
	droppedWins := 0

	for _, w := range windows {
		chunk := pcm[w.start*2 : w.end*2]
		vec, err := enc.Encode(ctx, chunk)
		if err != nil {
			return FilterResult{}, err
		}
		sc, err := Score(p, vec)
		if err != nil {
			return FilterResult{}, err
		}
		if sc > bestScore {
			bestScore = sc
		}
		if sc < minScore {
			minScore = sc
		}
		keep := sc >= winTh
		if keep {
			keptWins++
		} else {
			droppedWins++
		}
		scored = append(scored, scoredWindow{span: w, score: sc, keep: keep})
	}

	if keptWins == 0 {
		return FilterResult{
			Matched:         false,
			Filtered:        false,
			Score:           bestScore,
			BestScore:       bestScore,
			MinScore:        minScore,
			Threshold:       th,
			KeptSegments:    0,
			DroppedSegments: droppedWins,
			DroppedDuration: spansDuration(turns),
		}, nil
	}

	if droppedWins == 0 {
		finalScore := bestScore
		matched := bestScore >= th
		if !matched {
			res, err := VerifyPCM(ctx, enc, p, pcm, th)
			if err != nil {
				return FilterResult{}, err
			}
			finalScore = res.Score
			matched = res.Matched
		}
		return FilterResult{
			Matched:         matched,
			Filtered:        false,
			Score:           finalScore,
			BestScore:       bestScore,
			MinScore:        minScore,
			Threshold:       th,
			KeptSegments:    keptWins,
			DroppedSegments: 0,
			KeptDuration:    spansDuration(turns),
		}, nil
	}

	var keptSpans []sampleSpan
	var rejectedSpans []sampleSpan
	for _, sw := range scored {
		if sw.keep {
			keptSpans = append(keptSpans, sw.span)
		} else {
			rejectedSpans = append(rejectedSpans, sw.span)
		}
	}
	keptSpans = unionSpans(keptSpans)
	rejectedOnly := subtractSpans(unionSpans(rejectedSpans), keptSpans)
	if spansDuration(rejectedOnly) < MinSpeechDuration {
		finalScore := bestScore
		matched := bestScore >= th
		if !matched {
			res, err := VerifyPCM(ctx, enc, p, pcm, th)
			if err != nil {
				return FilterResult{}, err
			}
			finalScore = res.Score
			matched = res.Matched
		}
		return FilterResult{
			Matched:         matched,
			Filtered:        false,
			Score:           finalScore,
			BestScore:       bestScore,
			MinScore:        minScore,
			Threshold:       th,
			KeptSegments:    keptWins,
			DroppedSegments: 0,
			KeptDuration:    spansDuration(turns),
		}, nil
	}

	// Attach tiny voiced fragments near kept owner spans when they do not overlap rejected speech.
	attachGap := msToSamples(filterTinyAttachMS)
	for _, frag := range tinyFragments {
		if overlapsAny(frag, rejectedOnly) {
			continue
		}
		if nearAny(frag, keptSpans, attachGap) {
			keptSpans = append(keptSpans, frag)
		}
	}
	keptSpans = unionSpans(keptSpans)
	keptSpans = padSpansSafely(keptSpans, rejectedOnly, totalSamples, msToSamples(filterEdgePadMS))

	filteredPCM := extractSpansPCM(pcm, keptSpans, msToSamples(filterFadeMS), msToSamples(filterCutSilenceMS))
	keptDur := pcmDuration(len(filteredPCM))
	if keptDur < MinSpeechDuration {
		return FilterResult{
			Matched:         false,
			Filtered:        false,
			Score:           bestScore,
			BestScore:       bestScore,
			MinScore:        minScore,
			Threshold:       th,
			KeptSegments:    0,
			DroppedSegments: len(windows),
			DroppedDuration: spansDuration(turns),
		}, nil
	}

	verifyAudio := filteredPCM
	maxBytes := int(MaxVerifyDuration/time.Second) * SampleRate * 2
	if len(verifyAudio) > maxBytes {
		verifyAudio = verifyAudio[:maxBytes]
	}
	vec, err := enc.Encode(ctx, verifyAudio)
	if err != nil {
		return FilterResult{}, err
	}
	combinedScore, err := Score(p, vec)
	if err != nil {
		return FilterResult{}, err
	}
	matched := combinedScore >= th || (keptDur < 2500*time.Millisecond && bestScore >= th && combinedScore >= winTh)
	if !matched {
		return FilterResult{
			Matched:         false,
			Filtered:        false,
			Score:           combinedScore,
			BestScore:       bestScore,
			MinScore:        minScore,
			Threshold:       th,
			KeptSegments:    0,
			DroppedSegments: len(windows),
			DroppedDuration: spansDuration(turns),
		}, nil
	}

	return FilterResult{
		Matched:         true,
		Filtered:        true,
		PCM:             filteredPCM,
		Score:           combinedScore,
		BestScore:       bestScore,
		MinScore:        minScore,
		Threshold:       th,
		KeptSegments:    keptWins,
		DroppedSegments: droppedWins,
		KeptDuration:    spansDuration(keptSpans),
		DroppedDuration: spansDuration(rejectedOnly),
	}, nil
}

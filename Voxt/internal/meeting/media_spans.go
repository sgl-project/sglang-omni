package meeting

import (
	"math"
	"time"
)

// span is a stretch of the meeting's timeline.
type span struct{ Start, End time.Duration }

// The rules that turn the system track's level and capture.others' level
// into video stretches. They err toward finding none: a call's voices
// marked as a video would lose their speakers and leave the summary's
// discussion.
const (
	mediaBin      = 500 * time.Millisecond
	mediaQuietDB  = -50.0            // a bin under it is silence: neither side
	mediaShare    = 0.6              // others' share of the system power that makes a bin a video's
	mediaCallBins = 2                // this many call bins in a row end a stretch (1 s)
	mediaGap      = 3 * time.Second  // silence a stretch may hold
	mediaMin      = 30 * time.Second // the video's own sound a stretch needs
)

type binKind uint8

const (
	binQuiet binKind = iota
	binMedia
	binCall
)

// mediaSpans finds the stretches where other apps' sound (others) carried
// the system track's sound (system): at least mediaMin of it, broken by a
// second of the call's own sound or more than mediaGap of silence.
func mediaSpans(system, others []levelPoint) []span {
	if len(system) == 0 || len(others) == 0 {
		return nil
	}
	end := max(system[len(system)-1].at, others[len(others)-1].at)
	n := int(end/mediaBin) + 1
	sys, oth := binPower(system, n), binPower(others, n)
	kinds := make([]binKind, n)
	for i := range kinds {
		switch {
		case math.IsNaN(sys[i]) || 10*math.Log10(sys[i]) < mediaQuietDB:
			kinds[i] = binQuiet
		case !math.IsNaN(oth[i]) && oth[i] >= mediaShare*sys[i]:
			kinds[i] = binMedia
		default:
			kinds[i] = binCall // the meeting app's sound, or others' level missing
		}
	}
	var out []span
	first, last, media, calls := -1, -1, 0, 0
	flush := func() {
		if first >= 0 && time.Duration(media)*mediaBin >= mediaMin {
			out = append(out, span{time.Duration(first) * mediaBin, time.Duration(last+1) * mediaBin})
		}
		first, last, media, calls = -1, -1, 0, 0
	}
	for i, k := range kinds {
		switch k {
		case binMedia:
			if first < 0 {
				first = i
			}
			last, media, calls = i, media+1, 0
		case binCall:
			if calls++; calls >= mediaCallBins {
				flush()
			}
		case binQuiet:
			if first >= 0 && time.Duration(i-last)*mediaBin > mediaGap {
				flush()
			}
		}
	}
	flush()
	return out
}

// binPower is the mean linear power of the points in each bin, NaN for a
// bin without points.
func binPower(points []levelPoint, n int) []float64 {
	sum, count := make([]float64, n), make([]int, n)
	for _, p := range points {
		if i := int(p.at / mediaBin); i >= 0 && i < n {
			sum[i] += math.Pow(10, p.db/10)
			count[i]++
		}
	}
	for i := range sum {
		if count[i] == 0 {
			sum[i] = math.NaN()
		} else {
			sum[i] /= float64(count[i])
		}
	}
	return sum
}

// inSpans says whether at least half of [start, end) lies in spans.
func inSpans(spans []span, start, end time.Duration) bool {
	if end <= start {
		return false
	}
	var covered time.Duration
	for _, s := range spans {
		if lo, hi := max(start, s.Start), min(end, s.End); hi > lo {
			covered += hi - lo
		}
	}
	return covered*2 >= end-start
}

package voiceprint

import (
	"encoding/binary"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

type sampleSpan struct {
	start int
	end   int
}

func msToSamples(ms int) int {
	return ms * SampleRate / 1000
}

func boolInt(b bool) int {
	if b {
		return 1
	}
	return 0
}

func durIf(ok bool, d time.Duration) time.Duration {
	if ok {
		return d
	}
	return 0
}

func mergeSpeechTurns(segs []vad.Segment, n, maxGap int) []sampleSpan {
	var out []sampleSpan
	for _, s := range segs {
		st := max(0, s.Start)
		en := min(n, s.End)
		if en <= st {
			continue
		}
		if len(out) > 0 && st-out[len(out)-1].end <= maxGap {
			if en > out[len(out)-1].end {
				out[len(out)-1].end = en
			}
			continue
		}
		out = append(out, sampleSpan{start: st, end: en})
	}
	return out
}

func buildScoringWindows(turns []sampleSpan) (windows []sampleSpan, tiny []sampleSpan) {
	minWin := msToSamples(filterMinWinMS)
	splitTurn := msToSamples(filterSplitTurnMS)
	winLen := msToSamples(filterWindowMS)
	hop := msToSamples(filterHopMS)
	tailMin := msToSamples(filterTailMinMS)

	for _, t := range turns {
		dur := t.end - t.start
		if dur < minWin {
			tiny = append(tiny, t)
			continue
		}
		if dur <= splitTurn {
			windows = append(windows, t)
			continue
		}
		for pos := t.start; pos < t.end; pos += hop {
			end := pos + winLen
			if end >= t.end {
				rem := t.end - pos
				if len(windows) > 0 && windows[len(windows)-1].end > t.start && rem < tailMin {
					windows[len(windows)-1].end = t.end
				} else {
					st := max(t.start, t.end-winLen)
					if len(windows) == 0 || windows[len(windows)-1].start != st || windows[len(windows)-1].end != t.end {
						windows = append(windows, sampleSpan{start: st, end: t.end})
					}
				}
				break
			}
			windows = append(windows, sampleSpan{start: pos, end: end})
		}
	}
	return windows, tiny
}

func unionSpans(spans []sampleSpan) []sampleSpan {
	if len(spans) <= 1 {
		return spans
	}
	cp := append([]sampleSpan(nil), spans...)
	for i := 1; i < len(cp); i++ {
		cur := cp[i]
		j := i - 1
		for j >= 0 && cp[j].start > cur.start {
			cp[j+1] = cp[j]
			j--
		}
		cp[j+1] = cur
	}
	out := []sampleSpan{cp[0]}
	for _, s := range cp[1:] {
		last := &out[len(out)-1]
		if s.start <= last.end {
			if s.end > last.end {
				last.end = s.end
			}
		} else {
			out = append(out, s)
		}
	}
	return out
}

func subtractSpans(base, cut []sampleSpan) []sampleSpan {
	if len(base) == 0 || len(cut) == 0 {
		return base
	}
	var out []sampleSpan
	for _, b := range base {
		cur := []sampleSpan{b}
		for _, c := range cut {
			var next []sampleSpan
			for _, seg := range cur {
				if c.end <= seg.start || c.start >= seg.end {
					next = append(next, seg)
					continue
				}
				if c.start > seg.start {
					next = append(next, sampleSpan{start: seg.start, end: c.start})
				}
				if c.end < seg.end {
					next = append(next, sampleSpan{start: c.end, end: seg.end})
				}
			}
			cur = next
		}
		out = append(out, cur...)
	}
	return out
}

func overlapsAny(s sampleSpan, list []sampleSpan) bool {
	for _, o := range list {
		if s.start < o.end && o.start < s.end {
			return true
		}
	}
	return false
}

func nearAny(s sampleSpan, list []sampleSpan, maxGap int) bool {
	for _, o := range list {
		if s.end+maxGap >= o.start && s.start <= o.end+maxGap {
			return true
		}
	}
	return false
}

func padSpansSafely(kept, rejected []sampleSpan, totalSamples, pad int) []sampleSpan {
	out := make([]sampleSpan, len(kept))
	for i, s := range kept {
		st := max(0, s.start-pad)
		en := min(totalSamples, s.end+pad)
		for _, r := range rejected {
			if r.end <= s.start && r.end > st {
				st = r.end
			}
			if r.start >= s.end && r.start < en {
				en = r.start
			}
		}
		out[i] = sampleSpan{start: st, end: en}
	}
	return unionSpans(out)
}

func spansDuration(spans []sampleSpan) time.Duration {
	var total int
	for _, s := range spans {
		if s.end > s.start {
			total += s.end - s.start
		}
	}
	return time.Duration(total) * time.Second / SampleRate
}

func extractSpansPCM(pcm []byte, spans []sampleSpan, fadeSamples, gapSilenceSamples int) []byte {
	totalSamples := 0
	for i, s := range spans {
		totalSamples += s.end - s.start
		if i > 0 {
			totalSamples += gapSilenceSamples
		}
	}
	out := make([]byte, 0, totalSamples*2)
	silence := make([]byte, gapSilenceSamples*2)
	for i, s := range spans {
		if i > 0 && len(silence) > 0 {
			out = append(out, silence...)
		}
		startByte := len(out)
		segLen := s.end - s.start
		out = append(out, pcm[s.start*2:s.end*2]...)
		f := min(fadeSamples, segLen/2)
		if f > 0 {
			fadePCM(out[startByte:], f, true)
			fadePCM(out[startByte+(segLen-f)*2:], f, false)
		}
	}
	return out
}

func fadePCM(b []byte, samples int, up bool) {
	for i := range samples {
		g := (float64(i) + 0.5) / float64(samples)
		if !up {
			g = 1.0 - g
		}
		v := int16(binary.LittleEndian.Uint16(b[i*2:]))
		binary.LittleEndian.PutUint16(b[i*2:], uint16(int16(float64(v)*g)))
	}
}

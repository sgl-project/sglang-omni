package meeting

import (
	"cmp"
	"math"
	"slices"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

// shortVoiceAudio takes only exclusive speech from a finalized system row.
// The caller must reject overlap, unknown provenance and stale consent before use.
// A single right-padded query never contributes to enrollment.
func shortVoiceAudio(pcm []byte) []byte {
	if len(pcm) < 4*asr.BytesPerSecond/5 || len(pcm) >= voiceMinimum || len(pcm)%2 != 0 {
		return nil
	}
	active := 0
	for _, s := range vad.Analyze(pcm, asr.SampleRate, vad.Params{}).Segments {
		active += s.End - s.Start
	}
	if active < max(asr.SampleRate/2, len(pcm)/4) {
		return nil
	}
	buf := make([]byte, voiceMinimum)
	copy(buf, pcm)
	return buf
}

// shortVoiceChoice compares one normalized query with confirmed long examples.
// For a saved meeting the caller assigns a distinct chunk to each clean row.
// For fresh MOSS output chunk refers to the original decoder window. Never
// include an example containing the query itself. Keep rivals, even singletons.
func shortVoiceChoice(q voiceVector, labels map[int]string, anchors []voiceGroup, vectors []voiceVector) string {
	return shortVoiceVote(q, labels, anchors, vectors, 0.60, 0.58, 0.50, 0.13)
}

// A looped copy is a robustness check on padding, never a second example.
// Require a wider margin and the same winner for both versions of the clip.
func shortVoiceAgreement(q, loop voiceVector, labels map[int]string, anchors []voiceGroup, vectors []voiceVector) string {
	if voiceSimilarity(q, loop) < 0.72 {
		return ""
	}
	id := shortVoiceVote(q, labels, anchors, vectors, 0.46, 0.44, 0.36, 0.18)
	if id != "" && id == shortVoiceVote(loop, labels, anchors, vectors, 0.46, 0.44, 0.36, 0.18) {
		return id
	}
	return ""
}

func shortVoiceVote(q voiceVector, labels map[int]string, anchors []voiceGroup, vectors []voiceVector, center, first, second, margin float64) string {
	if len(anchors) < 2 || len(vectors) < len(anchors) {
		return ""
	}
	type voice struct {
		sum               voiceVector
		center, top, next float64
		chunk             int
	}
	profiles := make(map[string]*voice)
	for i, a := range anchors {
		if len(a.rows) == 0 {
			return ""
		}
		id := labels[a.rows[0]]
		if id == "" {
			return ""
		}
		p := profiles[id]
		if p == nil {
			p = &voice{chunk: -1}
			profiles[id] = p
		}
		for k, x := range vectors[i] {
			p.sum[k] += x
		}
		s := voiceSimilarity(q, vectors[i])
		switch {
		case s > p.top:
			if p.chunk != a.chunk {
				p.next = p.top
			}
			p.top, p.chunk = s, a.chunk
		case p.chunk != a.chunk && s > p.next:
			p.next = s
		}
	}
	if len(profiles) < 2 {
		return ""
	}
	best, id := 0.0, ""
	for candidate, p := range profiles {
		if !p.sum.normalize() {
			return ""
		}
		p.center = voiceSimilarity(q, p.sum)
		if p.center > best {
			best, id = p.center, candidate
		}
	}
	if best < center || math.IsNaN(best) || math.IsInf(best, 0) {
		return ""
	}
	p := profiles[id]
	if p.top < first || p.next < second {
		return ""
	}
	for other, r := range profiles {
		if other == id {
			continue
		}
		if r.top >= 0.60 || best-max(r.center, r.top) < margin {
			return ""
		}
	}
	return id
}

// shortVoiceProbes returns only finalized, isolated blank remote captions.
// Reserve the existing encoder capacity for long probes first. Use the whole
// raw track to retain blockers that did not qualify as confirmed examples.
func shortVoiceProbes(rows []Segment, pcm []byte, remaining int) []voiceProbe {
	if remaining <= 0 || len(pcm)%2 != 0 {
		return nil
	}
	order := make([]int, len(rows))
	for i := range rows {
		order[i] = i
	}
	slices.SortStableFunc(order, func(i, j int) int { return cmp.Compare(rows[i].Start, rows[j].Start) })
	var out []voiceProbe
	var until time.Duration
	for pos, i := range order {
		if len(out) >= min(remaining, maxVoiceGroups) {
			break
		}
		r := rows[i]
		left := until
		until = max(until, r.End)
		if r.Source != SourceSystem || !r.Final || r.Speaker != "" || strings.TrimSpace(r.Text) == "" || r.Start < left || r.End-r.Start < 800*time.Millisecond || r.End-r.Start >= 2*time.Second {
			continue
		}
		if pos+1 < len(order) && r.End > rows[order[pos+1]].Start {
			continue
		}
		w := r.mtdAudio
		if w.end > w.start && (r.Start < w.start || r.End > w.end || r.Start == w.start && r.End == w.end) {
			continue
		}
		const bytesMS = asr.BytesPerSecond / 1000
		start, end := r.Start.Milliseconds()*bytesMS, r.End.Milliseconds()*bytesMS
		if start < 0 || end <= start || end > int64(len(pcm)) {
			continue
		}
		if padded := shortVoiceAudio(pcm[start:end]); padded != nil {
			out = append(out, voiceProbe{row: i, clean: int(end - start), pcm: padded})
		}
	}
	return out
}

// A short-only review should not process minutes of a speaker's long answers
// to identify a one-second query. Retain every competing speaker. Spread up
// to four examples across the meeting and avoid the edges of long answers.
func shortVoiceAnchors(groups []voiceGroup) []voiceGroup {
	count := map[string]int{}
	for _, g := range groups {
		if len(g.pcm) >= voiceMinimum {
			count[g.id]++
		}
	}
	var out []voiceGroup
	seen := map[string]int{}
	for _, g := range groups {
		if len(g.pcm) < voiceMinimum {
			continue
		}
		n, k := count[g.id], seen[g.id]
		seen[g.id]++
		if n > 4 && k != 0 && k != (n-1)/3 && k != 2*(n-1)/3 && k != n-1 {
			continue
		}
		const limit = 4 * asr.BytesPerSecond
		if len(g.pcm) > limit {
			start := ((len(g.pcm) - limit) / 2) &^ 1
			g.pcm = g.pcm[start : start+limit]
		}
		out = append(out, g)
	}
	return out
}

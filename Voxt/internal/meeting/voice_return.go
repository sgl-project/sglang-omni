package meeting

import (
	"cmp"
	"slices"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

// In independent windows a local number says nothing about a previous
// speaker. A group without two seconds of exclusive PCM may still query
// established speakers. Limit extra audio to 1/16 of the original clips,
// with at most twelve padded queries, in the same encoder invocation.
func returnQueries(groups []voiceGroup, rows []Segment, audio [][]byte, limit int) ([]voiceGroup, [][]byte) {
	total := 0
	for _, clip := range audio {
		total += min(limit, len(clip))
	}
	space := min(12, maxVoiceGroups-len(audio), total/(16*voiceMinimum))
	if space < 1 {
		return nil, audio
	}
	var candidates []voiceGroup
	for _, g := range groups {
		if len(g.pcm) < asr.BytesPerSecond*4/5 || len(g.pcm) >= voiceMinimum {
			continue
		}
		valid := true
		for _, i := range g.rows {
			r := rows[i]
			w := r.mtdAudio
			if !r.Final || strings.TrimSpace(r.Text) == "" || w.end <= w.start || r.Start < w.start || r.End > w.end || r.Start >= r.End || r.End-r.Start >= 2*time.Second {
				valid = false
				break
			}
		}
		if valid {
			candidates = append(candidates, g)
		}
	}
	slices.SortStableFunc(candidates, func(a, b voiceGroup) int { return cmp.Compare(len(b.pcm), len(a.pcm)) })
	var queries []voiceGroup
	for _, g := range candidates {
		if padded := shortVoiceAudio(g.pcm); padded != nil {
			queries = append(queries, g)
			audio = append(audio, padded)
			if len(queries) == space {
				break
			}
		}
	}
	return queries, audio
}

// Revisit a single-window identity only after the meeting has supplied
// two independent examples of a possible match. A query cannot teach
// another query. No merge may override a local distinction or overlap.
func reconnectVoices(rows []Segment, labels map[int]string, anchors, queries []voiceGroup, vectors []voiceVector) {
	type claim struct {
		chunk int
		id    string
	}
	counts := map[string]int{}
	// An overlap anchor may survive in a window with too little clean
	// audio to produce any vector. Preserve that link as well as any
	// earlier assignment of the same ID to an unlabeled caption.
	first := map[string]int{}
	shared := map[string]bool{}
	for i, r := range rows {
		if r.Source != SourceSystem {
			continue
		}
		for _, id := range []string{r.Speaker, labels[i]} {
			if id == "" {
				continue
			}
			if c, ok := first[id]; ok && c != r.mtdChunk {
				shared[id] = true
			}
			first[id] = r.mtdChunk
		}
	}
	for _, g := range anchors {
		counts[labels[g.rows[0]]]++
	}
	var stable []voiceGroup
	var refs []voiceVector
	for i, g := range anchors {
		if counts[labels[g.rows[0]]] >= 2 {
			stable = append(stable, g)
			refs = append(refs, vectors[i])
		}
	}
	if len(stable) < 4 {
		return
	}
	type proposal struct {
		group voiceGroup
		id    string
	}
	var pending []proposal
	claims := map[claim]int{}
	consider := func(g voiceGroup, v voiceVector, short bool) {
		if shared[g.id] || shared[labels[g.rows[0]]] {
			return
		}
		var id string
		if short {
			id = shortVoiceVote(v, labels, stable, refs, .54, .51, .43, .16)
		} else {
			id = shortVoiceVote(v, labels, stable, refs, .50, .49, .40, .13)
		}
		if id == "" {
			return
		}
		// A similar but unresolved group might be a different speaker.
		for j, a := range anchors {
			if a.rows[0] == g.rows[0] {
				continue
			}
			other := labels[a.rows[0]]
			if counts[other] == 1 && voiceSimilarity(v, vectors[j]) >= .55 {
				return
			}
		}
		for k, r := range rows {
			if cmp.Or(labels[k], r.Speaker) != id {
				continue
			}
			if r.mtdChunk == g.chunk {
				return
			}
			for _, index := range g.rows {
				q := rows[index]
				if r.End > q.Start && r.Start < q.End {
					return
				}
			}
		}
		pending = append(pending, proposal{g, id})
		claims[claim{g.chunk, id}]++
	}
	for i, g := range anchors {
		if counts[labels[g.rows[0]]] == 1 {
			consider(g, vectors[i], false)
		}
	}
	for i, g := range queries {
		if labels[g.rows[0]] == "" {
			consider(g, vectors[len(vectors)-len(queries)+i], true)
		}
	}
	for _, p := range pending {
		if claims[claim{p.group.chunk, p.id}] != 1 {
			continue
		}
		conflict := false
		for _, other := range pending {
			if other.id != p.id || other.group.chunk == p.group.chunk {
				continue
			}
			for _, i := range p.group.rows {
				for _, j := range other.group.rows {
					if rows[i].Start < rows[j].End && rows[i].End > rows[j].Start {
						conflict = true
					}
				}
			}
		}
		if !conflict {
			for _, i := range p.group.rows {
				labels[i] = p.id
			}
		}
	}
}

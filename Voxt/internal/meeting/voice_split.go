package meeting

import (
	"cmp"
	"slices"
	"time"
)

// One local split can force a recurring voice into two competing profiles
// for the rest of the meeting. Preserve both IDs wherever they co-occur.
// Only reconnect separate windows after repeated adjacent boundaries,
// bidirectional acoustic support and no simultaneous speech.
func repairVoiceSplits(rows []Segment, labels map[int]string, groups []voiceGroup, vectors []voiceVector) {
	type profile struct {
		id      string
		center  voiceVector
		samples []int
		windows map[int]bool
		turns   []int
		rivals  int
	}
	byID := map[string]*profile{}
	var profiles []*profile
	for i, g := range groups {
		id := labels[g.rows[0]]
		if id == "" {
			return
		}
		p := byID[id]
		if p == nil {
			p = &profile{id: id, windows: map[int]bool{}}
			byID[id] = p
			profiles = append(profiles, p)
		}
		p.samples = append(p.samples, i)
		for k, x := range vectors[i] {
			p.center[k] += x
		}
	}
	for i, r := range rows {
		if p := byID[cmp.Or(labels[i], r.Speaker)]; p != nil {
			p.windows[r.mtdChunk] = true
			p.turns = append(p.turns, i)
		}
	}
	for _, p := range profiles {
		if !p.center.normalize() {
			return
		}
	}
	type pair struct{ a, b *profile }
	var pairs []pair
	for i, a := range profiles {
		for _, b := range profiles[:i] {
			s := voiceSimilarity(a.center, b.center)
			if s >= .70 {
				a.rivals++
				b.rivals++
			}
			if s >= .80 && len(a.samples) >= 5 && len(b.samples) >= 5 {
				pairs = append(pairs, pair{a, b})
			}
		}
	}
	supports := func(a, b *profile) bool {
		n, good := 0, 0
		for _, k := range a.samples {
			if b.windows[groups[k].chunk] {
				continue
			}
			n++
			if voiceSimilarity(vectors[k], b.center) >= .60 {
				good++
			}
		}
		return good >= 3 && 3*good >= 2*n
	}
	for _, pair := range pairs {
		a, b := pair.a, pair.b
		if a.rivals != 1 || b.rivals != 1 || !supports(a, b) || !supports(b, a) {
			continue
		}
		if !voiceSplitBoundaries(rows, labels, a.turns, b.turns) {
			continue
		}
		// Prefer the profile supported by more windows, then the first.
		if len(a.samples) > len(b.samples) {
			a, b = b, a
		}
		frozen := map[string]bool{}
		for _, i := range a.turns {
			if b.windows[rows[i].mtdChunk] {
				frozen[rows[i].Speaker] = true
			}
		}
		for _, i := range a.turns {
			r := rows[i]
			if !b.windows[r.mtdChunk] && !frozen[r.Speaker] && r.Speaker != "" && labels[i] == a.id {
				labels[i] = b.id
			}
		}
	}
}

func voiceSplitBoundaries(rows []Segment, labels map[int]string, a, b []int) bool {
	order := slices.Concat(a, b)
	slices.SortFunc(order, func(i, j int) int { return cmp.Compare(rows[i].Start, rows[j].Start) })
	touch := map[int]bool{}
	var end time.Duration
	for n, i := range order {
		r := rows[i]
		if !r.Final || r.Source != SourceSystem || r.End <= r.Start || r.Start < end {
			return false
		}
		if n > 0 && r.Start == end {
			j := order[n-1]
			if rows[j].mtdChunk == r.mtdChunk && labels[j] != "" && labels[i] != "" && labels[i] != labels[j] {
				touch[r.mtdChunk] = true
			}
		}
		end = r.End
	}
	return len(touch) >= 2
}

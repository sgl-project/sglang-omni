package meeting

import "slices"

// Early decisions only see a prefix of the meeting. Revisit splits once,
// after the last request, without feeding guesses back to the encoder.
// A shared assignment batch or actual overlap is evidence of two people.
// A chain of individually plausible links cannot override that evidence.
func reconcileVoices(labels map[int]string, rows []Segment, groups []voiceGroup, vectors []voiceVector) {
	type profile struct {
		id      string
		center  voiceVector
		anchors []int
	}
	var profiles []profile
	indices := map[string]int{}
	for i, g := range groups {
		id := labels[g.rows[0]]
		j, ok := indices[id]
		if !ok {
			j = len(profiles)
			profiles = append(profiles, profile{id: id})
			indices[id] = j
		}
		p := &profiles[j]
		p.anchors = append(p.anchors, i)
		for k, x := range vectors[i] {
			p.center[k] += x
		}
	}
	if len(profiles) < 2 {
		return
	}
	for i := range profiles {
		if !profiles[i].center.normalize() {
			return
		}
	}
	// Build connected components of independently supported profiles. Fail
	// closed on ambiguous chains and conflicting turns.
	const link = 0.60
	edges := make([][]int, len(profiles))
	for i, a := range profiles {
		if len(a.anchors) < 2 {
			continue
		}
		for j, b := range profiles[:i] {
			if len(b.anchors) < 2 || voiceSimilarity(a.center, b.center) <= link {
				continue
			}
			edges[i] = append(edges[i], j)
			edges[j] = append(edges[j], i)
		}
	}
	visited := make([]bool, len(profiles))
	for i := range profiles {
		if visited[i] || len(edges[i]) == 0 {
			continue
		}
		component := []int{i}
		visited[i] = true
		for n := 0; n < len(component); n++ {
			for _, next := range edges[component[n]] {
				if !visited[next] {
					visited[next] = true
					component = append(component, next)
				}
			}
		}
		var members []int
		consistent := true
		for n, j := range component {
			p := profiles[j]
			for _, prior := range component[:n] {
				if voiceSimilarity(p.center, profiles[prior].center) < 0.55 {
					consistent = false
				}
			}
			members = append(members, p.anchors...)
		}
		if !consistent || conflictingVoices(members, groups, rows) {
			continue
		}
		// Preserve the earliest number. Components are disjoint and ordered by
		// first appearance, independent of Go map iteration.
		for _, k := range members {
			for _, row := range groups[k].rows {
				labels[row] = profiles[i].id
			}
		}
	}
}

func conflictingVoices(members []int, groups []voiceGroup, rows []Segment) bool {
	seen := map[int]bool{}
	var turns []Segment
	for _, k := range members {
		g := groups[k]
		if seen[g.batch] {
			return true
		}
		seen[g.batch] = true
		for _, row := range g.rows {
			turns = append(turns, rows[row])
		}
	}
	slices.SortStableFunc(turns, bySegmentStart)
	for i, s := range turns {
		if i != 0 && turns[i-1].End > s.Start {
			return true
		}
	}
	return false
}

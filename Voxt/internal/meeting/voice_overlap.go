package meeting

import "time"

// Split windows can describe the very same samples twice. Only treat
// a seam as shared when both captions reach their adjacent request edges.
func sharedVoiceCut(a, b Segment) bool {
	const margin = 300 * time.Millisecond
	x, y := a.mtdAudio, b.mtdAudio
	return a.mtdChunk+1 == b.mtdChunk && x.start < y.start && y.start < x.end && x.end < y.end &&
		a.Start < y.start && b.End > x.end && a.End > b.Start &&
		a.End <= x.end && x.end-a.End <= margin && b.Start >= y.start && b.Start-y.start <= margin
}

// The first assignment is irreversible. Mask incompatible identities before
// optimization so a rejected edge cannot displace a better valid match.
func blockedVoices(rows []Segment, batch []voiceGroup, labels map[int]string, ids []string) [][]bool {
	if len(ids) == 0 {
		return nil
	}
	byID := make(map[string]int, len(ids))
	for j, id := range ids {
		byID[id] = j
	}
	// Check only prior turns that can still intersect this batch. The
	// number of groups is bounded but the number of subtitles is not.
	first := rows[batch[0].rows[0]].Start
	for _, g := range batch {
		for _, k := range g.rows {
			first = min(first, rows[k].Start)
		}
	}
	var active []int
	for k := range labels {
		if rows[k].End > first {
			active = append(active, k)
		}
	}
	if len(active) == 0 {
		return nil
	}
	blocked := make([][]bool, len(batch))
	for i, g := range batch {
		blocked[i] = make([]bool, len(ids))
		for _, k := range g.rows {
			b := rows[k]
			for _, prior := range active {
				a := rows[prior]
				if a.End <= b.Start || b.End <= a.Start || a.Speaker == b.Speaker || sharedVoiceCut(a, b) {
					continue
				}
				blocked[i][byID[labels[prior]]] = true
			}
		}
	}
	return blocked
}

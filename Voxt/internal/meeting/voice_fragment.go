package meeting

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

// At a decoder cut the shared part of a sentence belongs to neither
// sample. Test only the exclusive remainder, never the overlapping audio.
// A fragment is a query, never an enrollment or a vote for another query.
func fragmentAudio(groups []voiceGroup, rows []Segment, audio [][]byte) ([]voiceGroup, [][]byte) {
	var fragments []voiceGroup
	for _, g := range groups {
		if len(audio) >= maxVoiceGroups {
			break
		}
		if len(g.rows) != 1 || len(g.pcm) < 3*asr.BytesPerSecond/2 || len(g.pcm) >= voiceMinimum {
			continue
		}
		r := rows[g.rows[0]]
		if !r.Final || r.Text == "" || r.mtdAudio.end <= r.mtdAudio.start || r.Start < r.mtdAudio.start || r.End > r.mtdAudio.end {
			continue
		}
		k := g.rows[0]
		if !(k > 0 && sharedVoiceCut(rows[k-1], r) || k+1 < len(rows) && sharedVoiceCut(r, rows[k+1])) {
			continue
		}
		// Do not turn silence, a click or a long pause into a speaker.
		active := 0
		for _, s := range vad.Analyze(g.pcm, asr.SampleRate, vad.Params{}).Segments {
			active += s.End - s.Start
		}
		if active < asr.SampleRate*3/5 {
			continue
		}
		// The native encoder requires at least two seconds of PCM. Pad with
		// silence rather than repeating a voice or borrowing another turn.
		buf := make([]byte, voiceMinimum)
		copy(buf, g.pcm)
		fragments = append(fragments, g)
		audio = append(audio, buf)
	}
	return fragments, audio
}

// Demand close individual matches in two different decoder windows.
// Do not trust the centroid alone when the query is this short.
func matchVoiceFragments(labels map[int]string, rows []Segment, anchors, fragments []voiceGroup, vectors []voiceVector) {
	type claim struct {
		batch int
		id    string
	}
	proposals := map[claim]int{}
	for i, g := range fragments {
		probe := vectors[len(vectors)-len(fragments)+i]
		row := g.rows[0]
		target := rows[row]
		var id string
		best := 0.0
		for j, a := range anchors {
			score := voiceSimilarity(probe, vectors[j])
			if score > best {
				best, id = score, labels[a.rows[0]]
			}
		}
		if id == "" || best < 0.80 {
			continue
		}
		votes := map[int]bool{}
		rival := 0.0
		conflict := false
		for j, a := range anchors {
			score := voiceSimilarity(probe, vectors[j])
			if labels[a.rows[0]] != id {
				rival = max(rival, score)
				continue
			}
			if a.batch == g.batch {
				conflict = true
				break
			}
			if score >= 0.75 {
				votes[a.chunk] = true
			}
		}
		if conflict || len(votes) < 2 || rival >= 0.60 {
			continue
		}
		for j, other := range labels {
			if other == id && rows[j].Start < target.End && rows[j].End > target.Start {
				conflict = true
				break
			}
		}
		if !conflict {
			key := claim{g.batch, id}
			if _, taken := proposals[key]; taken {
				proposals[key] = -1
			} else {
				proposals[key] = row
			}
		}
	}
	for key, row := range proposals {
		if row < 0 {
			continue
		}
		conflict := false
		for other, j := range proposals {
			if other.id == key.id && j >= 0 && j != row && rows[j].Start < rows[row].End && rows[j].End > rows[row].Start {
				conflict = true
				break
			}
		}
		if !conflict {
			labels[row] = key.id
		}
	}
}

package meeting

import (
	"cmp"
	"errors"
	"slices"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

const (
	voiceLimit     = 12 * asr.BytesPerSecond
	voiceMinimum   = 2 * asr.BytesPerSecond
	maxVoiceGroups = 512
)

type voiceProbe struct {
	row   int
	clean int
	pcm   []byte
}

// A request with more than eight distinct labels used to disable matching
// for the whole meeting. For these meetings, give the same voice another
// chance to match after a short interval, even if MOSS changed its number.
// Never split overlapping captions into independent assignments. On very
// long recordings retain pooled assignment to bound the number of inputs.
func fragmentedVoices(rows []Segment) bool {
	local := map[string]bool{}
	chunk, count := 0, 0
	fragmented := false
	for _, r := range rows {
		if r.Source != SourceSystem || speakerNumber(r.Speaker) == 0 {
			continue
		}
		count++
		if count > maxVoiceGroups {
			return false
		}
		if r.mtdChunk != chunk {
			clear(local)
			chunk = r.mtdChunk
		}
		local[r.Speaker] = true
		fragmented = fragmented || len(local) > 8
	}
	return fragmented
}

// Sweep the original timestamps, including across hard cuts. One owner
// per (batch, local label) means repeated captions count once. Unlabeled
// rows block enrollment even when they cannot be labeled themselves.
func voiceGroups(rows []Segment, pcm []byte, fragmented bool) ([]voiceGroup, []voiceProbe, error) {
	type edge struct{ at, owner, delta int }
	edges := make([]edge, 0, 2*len(rows))
	var groups []voiceGroup
	var probes []voiceProbe
	local := map[string]int{}
	batch := -1
	var until time.Duration
	const bytesPerMS = asr.BytesPerSecond / 1000
	for i, row := range rows {
		if row.Source != SourceSystem {
			continue
		}
		owner := 0 // zero blocks sampling, positive owners index groups
		if speakerNumber(row.Speaker) != 0 {
			newChunk := len(groups) == 0 || groups[len(groups)-1].chunk != row.mtdChunk
			if newChunk || fragmented && row.Start >= until {
				batch++
				clear(local)
				// Anchor to the input window. Starting the clock on each
				// next turn lets long responses shift every later boundary.
				const interval = 12 * time.Second
				until = row.mtdAudio.start + (row.Start - row.mtdAudio.start).Truncate(interval) + interval
			}
			until = max(until, row.End)
			owner = local[row.Speaker]
			if owner == 0 {
				if len(groups) == maxVoiceGroups {
					return nil, nil, errors.New("meeting: too many speaker groups for voice matching")
				}
				groups = append(groups, voiceGroup{chunk: row.mtdChunk, batch: batch, id: row.Speaker})
				owner = len(groups)
				local[row.Speaker] = owner
			}
			g := &groups[owner-1]
			g.rows = append(g.rows, i)
		}
		start, end := row.Start, row.End
		w := row.mtdAudio
		if w.end > w.start {
			start = max(start, w.start)
			end = min(end, w.end)
		}
		a, b := start.Milliseconds()*bytesPerMS, min(end.Milliseconds()*bytesPerMS, int64(len(pcm)))
		if start < 0 || b <= a {
			continue
		}
		// Do not infer an identity for a whole-window plain-text fallback.
		wholeWindow := start.Milliseconds() == w.start.Milliseconds() && end.Milliseconds() == w.end.Milliseconds()
		if row.Speaker == "" && row.Final && strings.TrimSpace(row.Text) != "" &&
			start == row.Start && end == row.End && end.Milliseconds()*bytesPerMS <= int64(len(pcm)) &&
			!wholeWindow && b-a >= voiceMinimum && b-a <= voiceLimit && len(probes) < maxVoiceGroups {
			probes = append(probes, voiceProbe{row: i, pcm: pcm[a:b:b]})
			owner = -len(probes)
		}
		edges = append(edges, edge{int(a), owner, 1}, edge{int(b), owner, -1})
	}
	slices.SortFunc(edges, func(a, b edge) int { return cmp.Compare(a.at, b.at) })
	// Plan clean spans before copying. Most samples already occupy a
	// contiguous range of the original track, even with duplicate rows.
	type span struct{ start, end int }
	type sample struct {
		parts []span
		size  int
	}
	samples := make([]sample, len(groups))
	active := map[int]int{}
	last := 0
	for _, e := range edges {
		if e.at > last && len(active) == 1 {
			for owner := range active {
				if owner < 0 {
					probes[-owner-1].clean += e.at - last
				} else if owner > 0 {
					sample := &samples[owner-1]
					if sample.size >= voiceLimit {
						continue
					}
					end := min(e.at, last+voiceLimit-sample.size)
					if n := len(sample.parts); n > 0 && sample.parts[n-1].end == last {
						sample.parts[n-1].end = end
					} else {
						sample.parts = append(sample.parts, span{last, end})
					}
					sample.size += end - last
				}
			}
		}
		last = e.at
		active[e.owner] += e.delta
		if active[e.owner] == 0 {
			delete(active, e.owner)
		}
	}
	for i, sample := range samples {
		switch len(sample.parts) {
		case 0:
			continue
		case 1:
			// Callers read these samples synchronously. Clamp capacity so
			// appending to a clip cannot overwrite neighboring speech.
			p := sample.parts[0]
			groups[i].pcm = pcm[p.start:p.end:p.end]
		default:
			clip := make([]byte, 0, sample.size)
			for _, p := range sample.parts {
				clip = append(clip, pcm[p.start:p.end]...)
			}
			groups[i].pcm = clip
		}
	}
	probes = slices.DeleteFunc(probes, func(p voiceProbe) bool { return p.clean != len(p.pcm) })
	return groups, probes[:min(len(probes), maxVoiceGroups-len(groups))], nil
}

// A probe cannot teach the next probe. In addition to a clear lead
// against all other profiles, require direct evidence in two independent
// groups. A single outlier must not speak for an entire profile.
func recoverVoiceLabels(labels map[int]string, probes []voiceProbe, anchors []voiceGroup, vectors []voiceVector) {
	if len(probes) == 0 {
		return
	}
	profiles := voiceProfiles(labels, anchors, vectors)
	if len(profiles) == 0 {
		return
	}
	for i, p := range probes {
		v := vectors[len(anchors)+i]
		best, second, id := 0.0, 0.0, ""
		for _, profile := range profiles {
			score := voiceSimilarity(v, profile.center)
			if score > best {
				best, second, id = score, best, profile.id
			} else {
				second = max(second, score)
			}
		}
		if best < 0.72 || best-second < 0.10 {
			continue
		}
		first := -1
		conflict := false
		confirmed := false
		for j, g := range anchors {
			similarity := voiceSimilarity(v, vectors[j])
			if labels[g.rows[0]] != id {
				if similarity >= best-0.05 {
					conflict = true
					break
				}
				continue
			}
			if similarity <= 0.60 {
				continue
			}
			if first < 0 {
				first = g.chunk
			} else if first != g.chunk {
				confirmed = true
			}
		}
		if confirmed && !conflict {
			labels[p.row] = id
		}
	}
}

func voiceSimilarity(a, b voiceVector) float64 {
	var score float64
	for i, x := range a {
		score += float64(x) * float64(b[i])
	}
	return score
}

type voiceProfile struct {
	id      string
	center  voiceVector
	anchors []int
}

// Keep first appearance order and the original windows for independent votes.
// Never score a partial profile if an anchor has no label or an invalid center.
func voiceProfiles(labels map[int]string, groups []voiceGroup, vectors []voiceVector) []voiceProfile {
	if len(vectors) < len(groups) {
		return nil
	}
	var profiles []voiceProfile
	indices := map[string]int{}
	for i, g := range groups {
		if len(g.rows) == 0 {
			return nil
		}
		id := labels[g.rows[0]]
		if id == "" {
			return nil
		}
		j, ok := indices[id]
		if !ok {
			j = len(profiles)
			profiles = append(profiles, voiceProfile{id: id})
			indices[id] = j
		}
		p := &profiles[j]
		p.anchors = append(p.anchors, i)
		for k, x := range vectors[i] {
			p.center[k] += x
		}
	}
	for i := range profiles {
		if !profiles[i].center.normalize() {
			return nil
		}
	}
	return profiles
}

// Crop away from turn boundaries on a PCM16 sample boundary.
func centerVoiceClip(clip []byte, limit int) []byte {
	if len(clip) <= limit {
		return clip
	}
	start := ((len(clip) - limit) / 2) &^ 1
	return clip[start : start+limit : start+limit]
}

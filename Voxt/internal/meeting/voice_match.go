package meeting

import (
	"context"
	"errors"
	"math"
	"strconv"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

type voicePass struct {
	model      *VoiceModel
	labels     map[int]string
	liveLabels map[int]string
	head       int // the system lines a merged meeting kept from its stream, speakers and all
}

func trackRows(src Source, segs []Segment) []store.MeetingSegment {
	rows := make([]store.MeetingSegment, 0, len(segs))
	for _, s := range segs {
		rows = append(rows, segmentToStore(s, src))
	}
	return rows
}

// The inference can outlast a rename, transcript edit or recording expiry.
// Commit both tracks against the same snapshot, including on encoder failure.
func (v voicePass) save(ctx context.Context, cfg Config, mt store.Meeting, previous []store.MeetingSegment, done map[Source][]Segment) error {
	tracks := make(map[store.SegmentSource]store.MatchedTrack)
	for src, segs := range done {
		var track store.MatchedTrack
		if src == SourceSystem && v.liveLabels != nil {
			track.LiveLabels = v.liveLabels
		} else if src == SourceSystem && len(v.labels) != 0 && v.model.consent.Err() == nil {
			for i, id := range v.labels {
				segs[i].Speaker = id
			}
		} else if src == SourceSystem {
			keepLiveSpeakers(segs[min(v.head, len(segs)):], src, previous, speakerNames(mt.Speakers))
		}
		track.Rows = trackRows(src, segs)
		tracks[toSegmentSource(src)] = track
	}
	saved, err := cfg.Store.SaveMatchedTracks(ctx, mt, previous, tracks)
	if err != nil {
		return err
	}
	if !saved {
		return ErrFinalizeRetry
	}
	return nil
}

type voiceVector [192]float32

func (v *voiceVector) normalize() bool {
	var sum float64
	for _, x := range v {
		sum += float64(x) * float64(x)
	}
	if sum < 1e-8 || math.IsNaN(sum) || math.IsInf(sum, 0) {
		return false
	}
	scale := float32(1 / math.Sqrt(sum))
	for i := range v {
		v[i] *= scale
	}
	return true
}

type voiceGroup struct {
	chunk int
	id    string
	rows  []int
	pcm   []byte
}

// Pool a local speaker's turns in transcript order. Cap each inference:
// CAM++'s intermediate tensors grow with the length of the utterance.
func voiceGroups(rows []Segment, pcm []byte) []voiceGroup {
	const limit = 12 * asr.BytesPerSecond
	var groups []voiceGroup
	local := map[string]int{}
	for i, row := range rows {
		if row.Source != SourceSystem || speakerNumber(row.Speaker) == 0 {
			continue
		}
		if len(groups) > 0 && groups[len(groups)-1].chunk != row.mtdChunk {
			clear(local)
		}
		pos, found := local[row.Speaker]
		if !found {
			if len(local) == 8 || len(groups) == 512 {
				return nil
			}
			pos = len(groups)
			local[row.Speaker] = pos
			groups = append(groups, voiceGroup{chunk: row.mtdChunk, id: row.Speaker})
		}
		g := &groups[pos]
		g.rows = append(g.rows, i)
		const bytesPerMS = asr.BytesPerSecond / 1000
		start, end := row.Start.Milliseconds()*bytesPerMS, row.End.Milliseconds()*bytesPerMS
		if start < 0 || start >= int64(len(pcm)) || end <= start || len(g.pcm) == limit {
			continue
		}
		end = min(end, int64(len(pcm)), start+int64(limit-len(g.pcm)))
		g.pcm = append(g.pcm, pcm[start:end]...)
	}
	return groups
}

// The mask records which of a request's (at most eight) voices have been
// matched. Walking masks backwards lets each existing voice win at most once.
// Maximize total evidence above the threshold, not the first plausible pair.
func assignVoices(local, sums []voiceVector) [8]int {
	const threshold = 0.60
	type assignment struct {
		score float64
		ids   [8]int // one-based; zero starts a new speaker
	}
	states := make([]assignment, 1<<len(local))
	var best assignment
	for j, center := range sums {
		if !center.normalize() {
			continue
		}
		var gain [8]float64
		for i, v := range local {
			for k, x := range v {
				gain[i] += float64(x) * float64(center[k])
			}
			gain[i] -= threshold
		}
		for mask := len(states) - 1; mask >= 0; mask-- {
			if mask != 0 && states[mask].score == 0 {
				continue
			}
			for i := range local {
				if mask&(1<<i) != 0 || gain[i] <= 0 {
					continue
				}
				next := states[mask]
				next.score += gain[i]
				next.ids[i] = j + 1
				target := mask | (1 << i)
				if next.score > states[target].score {
					states[target] = next
					if next.score > best.score {
						best = next
					}
				}
			}
		}
	}
	return best.ids
}

// Return a complete proposal, never partially rewrite the MOSS fallback.
func (m *VoiceModel) match(ctx context.Context, rows []Segment, pcm []byte) (map[int]string, error) {
	if m == nil || m.consent.Err() != nil || ctx.Err() != nil || len(pcm)%2 != 0 {
		return nil, nil
	}
	groups := voiceGroups(rows, pcm)
	reserved := map[string]bool{}
	var eligible []voiceGroup
	var audio [][]byte
	highest := 0
	for _, g := range groups {
		highest = max(highest, speakerNumber(g.id))
		if len(g.pcm) < 2*asr.BytesPerSecond {
			reserved[g.id] = true
			continue
		}
		eligible = append(eligible, g)
		audio = append(audio, g.pcm)
	}
	if len(eligible) < 2 || eligible[0].chunk == eligible[len(eligible)-1].chunk || highest > math.MaxInt-len(eligible) {
		return nil, nil
	}
	ctx, cancel := context.WithTimeout(ctx, 2*time.Minute)
	defer cancel()
	stop := context.AfterFunc(m.consent, cancel)
	defer stop()
	if m.consent.Err() != nil {
		return nil, nil
	}
	vectors, err := m.encode(ctx, audio)
	if err != nil || ctx.Err() != nil || m.consent.Err() != nil {
		return nil, err
	}
	if len(vectors) != len(audio) {
		return nil, errors.New("incomplete voice results")
	}
	for i := range vectors {
		if !vectors[i].normalize() {
			return nil, errors.New("invalid voice vector")
		}
	}
	labels := map[int]string{}
	var sums []voiceVector
	var ids []string
	for start := 0; start < len(eligible); {
		end := start + 1
		for end < len(eligible) && eligible[end].chunk == eligible[start].chunk {
			end++
		}
		matches := assignVoices(vectors[start:end], sums)
		for i := start; i < end; i++ {
			g := eligible[i]
			index := matches[i-start] - 1
			if index < 0 {
				index = len(ids)
				id := g.id
				if reserved[id] {
					highest++
					id = "s" + strconv.Itoa(highest)
				}
				reserved[id] = true
				ids = append(ids, id)
				sums = append(sums, voiceVector{})
			}
			seconds := float32(len(g.pcm)) / asr.BytesPerSecond
			for k, x := range vectors[i] {
				sums[index][k] += seconds * x
			}
			for _, row := range g.rows {
				labels[row] = ids[index]
			}
		}
		start = end
	}
	if len(eligible) != len(groups) {
		matchShortTurns(groups, labels)
	}
	return labels, nil
}

// MOSS restarts numbering in each chunk. Bridge a short turn only between
// two adjacent, matching voices. A distant match alone can join strangers.
func matchShortTurns(groups []voiceGroup, labels map[int]string) {
	type slot struct {
		chunk int
		id    string
	}
	encoded := map[slot]string{}
	claimed := map[slot]bool{}
	for _, g := range groups {
		if id := labels[g.rows[0]]; id != "" {
			encoded[slot{g.chunk, g.id}] = id
			claimed[slot{g.chunk, id}] = true
		}
	}
	for _, g := range groups {
		if labels[g.rows[0]] != "" || len(g.pcm) == 0 {
			continue
		}
		id := encoded[slot{g.chunk - 1, g.id}]
		if id == "" || id != encoded[slot{g.chunk + 1, g.id}] || claimed[slot{g.chunk, id}] {
			continue
		}
		for _, row := range g.rows {
			labels[row] = id
		}
	}
}

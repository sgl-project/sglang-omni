package meeting

import (
	"context"
	"errors"
	"math"
	"slices"
	"strconv"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

type voicePass struct {
	independent bool
	matchFailed bool
	model       *VoiceModel
	labels      map[int]string
	liveLabels  map[int]string
	head        int // the system lines a merged meeting kept from its stream, speakers and all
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
	fallback := false
	for src, segs := range done {
		var track store.MatchedTrack
		if src == SourceSystem {
			segs = slices.Clone(segs)
		}
		if src == SourceSystem && v.liveLabels != nil {
			track.LiveLabels = v.liveLabels
		} else if src == SourceSystem && len(v.labels) != 0 && v.model != nil && v.model.consent.Err() == nil {
			for i, id := range v.labels {
				segs[i].Speaker = id
			}
			// Number the final track, including unmatched short turns, in transcript order.
			numbers := map[string]string{}
			for i, row := range segs {
				if !IsNumberedSpeaker(row.Speaker) {
					continue
				}
				if numbers[row.Speaker] == "" {
					numbers[row.Speaker] = "s" + strconv.Itoa(len(numbers)+1)
				}
				segs[i].Speaker = numbers[row.Speaker]
			}
		} else if src == SourceSystem {
			if v.independent {
				fallback = clearIsolatedSpeakers(segs)
			}
			keepLiveSpeakers(segs[min(v.head, len(segs)):], src, previous, speakerNames(mt.Speakers))
		}
		track.Rows = trackRows(src, segs)
		tracks[toSegmentSource(src)] = track
	}
	parent := ctx
	if len(v.labels) > 0 && v.liveLabels == nil && v.model != nil {
		// The picker can be replaced while a long transcript is assembled.
		// A stale proposal must never modify the decoder's original rows.
		if cfg.VoiceModel == nil || cfg.VoiceModel() != v.model || v.model.consent.Err() != nil {
			v.labels = nil
			return v.save(ctx, cfg, mt, previous, done)
		}
		saveCtx, cancel := context.WithCancel(ctx)
		defer cancel()
		stop := context.AfterFunc(v.model.consent, cancel)
		defer stop()
		if v.model.consent.Err() != nil {
			v.labels = nil
			return v.save(ctx, cfg, mt, previous, done)
		}
		ctx = saveCtx
	}
	saved, err := cfg.Store.SaveMatchedTracks(ctx, mt, previous, tracks)
	if err != nil {
		// Only a consent cancellation can retry. Keep the same snapshot so a
		// concurrent user edit still rejects the write.
		if len(v.labels) > 0 && v.model != nil && v.model.consent.Err() != nil && parent.Err() == nil && errors.Is(err, context.Canceled) {
			v.labels = nil
			return v.save(parent, cfg, mt, previous, done)
		}
		return err
	}
	if !saved {
		return ErrFinalizeRetry
	}
	if cfg.Warn != nil {
		switch {
		case fallback:
			cfg.Warn("Voice matching unavailable. Left unconfirmed speakers in later independent segments blank.")
		case v.matchFailed:
			// An overlap can already anchor every turn, even if the encoder failed.
			cfg.Warn("Voice matching failed. Kept the original speaker labels.")
		}
	}
	return nil
}

// Later windows reuse a first-window ID only when the overlap anchored it.
// Never present an isolated decoder ID as a new person on matching failure.
func clearIsolatedSpeakers(rows []Segment) bool {
	first := -1
	known := map[string]bool{}
	cleared := false
	for i, r := range rows {
		if r.Speaker == "" {
			continue
		}
		if first < 0 {
			first = r.mtdChunk
		}
		if r.mtdChunk == first {
			known[r.Speaker] = true
		} else if !known[r.Speaker] {
			rows[i].Speaker = ""
			cleared = true
		}
	}
	return cleared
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
	batch int
	chunk int
	id    string
	rows  []int
	pcm   []byte
}

// Return a complete proposal, never partially rewrite the MOSS fallback.
func (m *VoiceModel) match(ctx context.Context, rows []Segment, pcm []byte) (map[int]string, error) {
	return m.matchLimited(ctx, rows, pcm, voiceLimit, false)
}

// A local number can recur in every independently decoded window. Bound
// the optional encoder work even on a busy machine. Expiry only discards
// the proposal, leaving the transcript and overlap anchors available.
func (m *VoiceModel) matchIndependent(ctx context.Context, rows []Segment, pcm []byte) (map[int]string, error) {
	length := time.Duration(len(pcm)/asr.BytesPerSecond) * time.Second
	limited, cancel := context.WithTimeout(ctx, min(90*time.Second, max(30*time.Second, length/6)))
	defer cancel()
	labels, err := m.matchLimited(limited, rows, pcm, 6*asr.BytesPerSecond, true)
	if limited.Err() != nil {
		return nil, limited.Err()
	}
	return labels, err
}

func (m *VoiceModel) matchLimited(ctx context.Context, rows []Segment, pcm []byte, limit int, independent bool) (map[int]string, error) {
	if m == nil || m.consent.Err() != nil || ctx.Err() != nil || len(pcm)%2 != 0 {
		return nil, nil
	}
	// No cross-window evidence means no possible proposal. Avoid
	// sorting or materializing samples on short meetings.
	if len(rows) < 2 || !slices.ContainsFunc(rows[1:], func(r Segment) bool { return r.mtdChunk != rows[0].mtdChunk }) {
		return nil, nil
	}
	fragmented := fragmentedVoices(rows)
	groups, probes, err := voiceGroups(rows, pcm, fragmented)
	if err != nil {
		return nil, err
	}
	reserved := map[string]bool{}
	var eligible []voiceGroup
	var audio [][]byte
	highest := 0
	for _, g := range groups {
		highest = max(highest, speakerNumber(g.id))
		if len(g.pcm) < voiceMinimum {
			reserved[g.id] = true
			continue
		}
		eligible = append(eligible, g)
		audio = append(audio, g.pcm)
	}
	if len(eligible) < 2 || eligible[0].chunk == eligible[len(eligible)-1].chunk || highest > math.MaxInt-len(eligible) {
		return nil, nil
	}
	for _, probe := range probes {
		audio = append(audio, probe.pcm)
	}
	var fragments []voiceGroup
	if fragmented {
		fragments, audio = fragmentAudio(groups, rows, audio)
	}
	var queries []voiceGroup
	revisit := independent && !fragmented && eligible[len(eligible)-1].chunk-eligible[0].chunk >= 2
	if revisit {
		queries, audio = returnQueries(groups, rows, audio, limit)
	}
	vectors, err := m.embeddings(ctx, audio, fragmented, limit)
	if err != nil || len(vectors) == 0 {
		return nil, err
	}
	labels := map[int]string{}
	var sums []voiceVector
	var ids []string
	for start := 0; start < len(eligible); {
		end := start + 1
		for end < len(eligible) && eligible[end].batch == eligible[start].batch {
			end++
		}
		blocked := blockedVoices(rows, eligible[start:end], labels, ids)
		matches := assignVoices(vectors[start:end], sums, blocked)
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
			seconds := float32(len(audio[i])) / asr.BytesPerSecond
			for k, x := range vectors[i] {
				sums[index][k] += seconds * x
			}
			for _, row := range g.rows {
				labels[row] = ids[index]
			}
		}
		start = end
	}
	reconcileVoices(labels, rows, eligible, vectors)
	if !fragmented && len(eligible) != len(groups) {
		matchShortTurns(groups, labels)
	}
	recoverVoiceLabels(labels, probes, eligible, vectors)
	matchVoiceFragments(labels, rows, eligible, fragments, vectors)
	if revisit {
		repairVoiceSplits(rows, labels, eligible, vectors)
		reconnectVoices(rows, labels, eligible, queries, vectors)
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

func (m *VoiceModel) embeddings(ctx context.Context, audio [][]byte, fragmented bool, limit int) ([]voiceVector, error) {
	if len(audio) == 0 || ctx.Err() != nil || m.consent.Err() != nil {
		return nil, nil
	}
	// Share the encoding budget across fragmented meetings. Center the
	// crop away from turn boundaries and keep whole PCM16 samples.
	if fragmented {
		limit = min(limit, max(5*asr.BytesPerSecond, 120*asr.BytesPerSecond/len(audio))&^1)
	}
	var inputBytes int64
	for i, clip := range audio {
		audio[i] = centerVoiceClip(clip, limit)
		inputBytes += int64(len(audio[i]))
	}
	// Allow up to real time on a busy machine, bounded by the parent
	// deadline and the revocable consent even for a long recording.
	budget := time.Duration(inputBytes) * time.Second / asr.BytesPerSecond
	ctx, cancel := context.WithTimeout(ctx, min(5*time.Minute, max(2*time.Minute, budget)))
	defer cancel()
	stop := context.AfterFunc(m.consent, cancel)
	defer stop()
	if m.consent.Err() != nil {
		return nil, nil
	}
	vectors, err := m.encode(ctx, audio)
	if ctx.Err() == context.DeadlineExceeded {
		return nil, context.DeadlineExceeded
	}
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
	return vectors, nil
}

package meeting

import (
	"context"
	"errors"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// A saved transcript lacks decoder request boundaries. Treat each confirmed
// line as independent evidence. Never reinterpret or renumber its labels.
func CanFillSpeakers(mt store.Meeting, rows []store.MeetingSegment) bool {
	if mt.Status != store.MeetingDone || mt.Audio == "" || !filepath.IsLocal(mt.Audio) || len(speakerNames(mt.Speakers)) != 0 {
		return false
	}
	var known, blank, shortBlank bool
	counts := map[string]int{}
	for _, r := range rows {
		if r.Source != store.SegmentSystem || !r.Final || r.StartMS < 0 || r.EndMS-r.StartMS < 800 || strings.TrimSpace(r.Text) == "" {
			continue
		}
		if r.EndMS-r.StartMS < 2000 {
			shortBlank = shortBlank || r.Speaker == ""
			continue
		}
		if r.Speaker == "" && r.EndMS-r.StartMS <= 12000 {
			blank = true
		}
		if IsNumberedSpeaker(r.Speaker) {
			counts[r.Speaker]++
			known = known || counts[r.Speaker] >= 2
		}
	}
	return known && (blank || shortBlank && len(counts) >= 2)
}

type SpeakerSuggestion struct {
	StartMS int64
	Speaker string
	// Short suggestions need a separate opt-in in addition to the final confirmation.
	Short    bool
	Excerpt  string
	Approved bool
}

// FillSpeakers uses the retained remote recording without invoking the ASR,
// transcript correction, summary generation or retention policy. Only a
// confirmed proposal may reach the snapshot-checked UPDATE.
func (m *Manager) FillSpeakers(ctx context.Context, id string, confirm func([]SpeakerSuggestion) bool) (int, error) {
	m.mu.Lock()
	if _, running := m.finalizing[id]; running || m.id == id && m.state.Active() {
		m.mu.Unlock()
		return 0, ErrBusy
	}
	m.finalizing[id] = finalPass{since: m.cfg.Now()}
	cfg := m.cfg
	m.mu.Unlock()
	defer m.releaseFinalPass(id)
	if cfg.VoiceModel == nil || confirm == nil {
		return 0, context.Canceled
	}
	model := cfg.VoiceModel()
	if model == nil || model.consent.Err() != nil {
		return 0, context.Canceled
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	stop := context.AfterFunc(model.consent, cancel)
	defer stop()
	mt, prev, err := cfg.Store.Meeting(ctx, id)
	if err != nil {
		return 0, err
	}
	if !CanFillSpeakers(mt, prev) {
		return 0, ErrFinalizeRetry
	}
	path, ok := trackFile(filepath.Join(cfg.Dir, mt.Audio), SourceSystem)
	if !ok {
		return 0, ErrNoRecording
	}
	pcm, rate, err := readTrackPCM(cfg, path)
	if err != nil {
		return 0, err
	}
	if rate != asr.SampleRate || len(pcm)%2 != 0 {
		return 0, errors.New("meeting: unexpected remote recording format")
	}
	var track []Segment
	for _, r := range prev {
		// Mic timestamps block short suggestions but never provide audio.
		track = append(track, storeSegmentToMeeting(r))
	}
	slices.SortStableFunc(track, bySegmentStart)
	labels, err := model.fillKnown(ctx, track, pcm)
	if err != nil {
		return 0, err
	}
	if ctx.Err() != nil {
		return 0, ctx.Err()
	}
	if model.consent.Err() != nil {
		return 0, context.Canceled
	}
	var preview []SpeakerSuggestion
	updates := map[int]string{}
	shortRows := map[int]int{}
	for i, r := range track {
		if label := labels[i]; label != "" && r.Speaker == "" {
			proposal := SpeakerSuggestion{StartMS: r.Start.Milliseconds(), Speaker: label}
			if r.End-r.Start < 2*time.Second {
				shortRows[len(preview)] = r.StoreIdx
				proposal.Short = true
				excerpt := []rune(strings.Join(strings.Fields(r.Text), " "))
				proposal.Excerpt = string(excerpt[:min(len(excerpt), 80)])
			}
			preview = append(preview, proposal)
			updates[r.StoreIdx] = label
		}
	}
	if len(updates) == 0 {
		return 0, nil
	}
	approved := confirm(preview)
	if ctx.Err() != nil {
		return 0, ctx.Err()
	}
	if !approved || model.consent.Err() != nil || cfg.VoiceModel() != model {
		return 0, context.Canceled
	}
	// Never accept label text or row identifiers from the review callback.
	for i, idx := range shortRows {
		if !preview[i].Approved {
			delete(updates, idx)
		}
	}
	if len(updates) == 0 {
		return 0, context.Canceled
	}
	saved, err := cfg.Store.FillSpeakerLabels(ctx, mt, prev, updates)
	if err != nil {
		return 0, err
	}
	if !saved {
		return 0, ErrFinalizeRetry
	}
	return len(updates), nil
}

func (m *VoiceModel) fillKnown(ctx context.Context, track []Segment, pcm []byte) (map[int]string, error) {
	// Do not let two duplicate or overlapping captions count as independent
	// examples. The same sweep also rejects probes containing another voice.
	rows := savedVoiceSamples(track)
	groups, probes, err := voiceGroups(rows, pcm, false)
	if err != nil {
		return nil, err
	}
	if len(groups) < 2 {
		return nil, nil
	}
	if len(probes) == 0 {
		groups = shortVoiceAnchors(groups)
	}
	var anchors []voiceGroup
	var audio [][]byte
	for _, g := range groups {
		if len(g.pcm) < voiceMinimum {
			continue
		}
		anchors = append(anchors, g)
		audio = append(audio, g.pcm)
	}
	if len(anchors) < 2 {
		return nil, nil
	}
	for _, p := range probes {
		audio = append(audio, p.pcm)
	}
	ids := map[string]bool{}
	for _, a := range anchors {
		ids[a.id] = true
	}
	var short []voiceProbe
	if len(ids) >= 2 && len(anchors) > len(ids) {
		short = shortVoiceProbes(track, pcm, maxVoiceGroups-len(audio))
	}
	if len(short)+len(probes) == 0 {
		return nil, nil
	}
	for _, p := range short {
		audio = append(audio, p.pcm)
	}
	loopStart := len(audio)
	for _, p := range short {
		if len(audio) == maxVoiceGroups {
			break
		}
		buf := make([]byte, voiceMinimum)
		for offset := 0; offset < len(buf); offset += p.clean {
			copy(buf[offset:], p.pcm[:p.clean])
		}
		audio = append(audio, buf)
	}
	vectors, err := m.embeddings(ctx, audio, false, voiceLimit)
	if err != nil || len(vectors) == 0 {
		return nil, err
	}
	labels := map[int]string{}
	for _, g := range anchors {
		labels[g.rows[0]] = g.id
	}
	recoverVoiceLabels(labels, probes, anchors, vectors)
	for i, p := range short {
		q := vectors[len(anchors)+len(probes)+i]
		id := shortVoiceChoice(q, labels, anchors, vectors)
		if id == "" && loopStart+i < len(vectors) {
			id = shortVoiceAgreement(q, vectors[loopStart+i], labels, anchors, vectors)
		}
		if id != "" {
			labels[p.row] = id
		}
	}
	for _, g := range anchors {
		delete(labels, g.rows[0])
	}
	return labels, nil
}

// Bound repeated evidence on long recordings. Spread samples across each
// speaker's timeline and keep at least half the encoder slots for blanks.
// Unselected captions still block overlapping audio and cannot become probes.
func savedVoiceSamples(track []Segment) []Segment {
	rows := slices.Clone(track)
	candidates := map[string][]int{}
	for i, row := range rows {
		rows[i].mtdChunk = i
		if row.Source != SourceSystem || !IsNumberedSpeaker(row.Speaker) {
			continue
		}
		rows[i].Final, rows[i].Speaker = false, ""
		if row.Final && strings.TrimSpace(row.Text) != "" && row.Start >= 0 && row.End-row.Start >= 2*time.Second {
			candidates[row.Speaker] = append(candidates[row.Speaker], i)
		}
	}
	limit := min(12, maxVoiceGroups/2/max(1, len(candidates)))
	if limit < 2 {
		return nil
	}
	for id, indices := range candidates {
		n := min(len(indices), limit)
		for k := range n {
			i := indices[k*(len(indices)-1)/max(1, n-1)]
			rows[i].Final, rows[i].Speaker = true, id
		}
	}
	return rows
}

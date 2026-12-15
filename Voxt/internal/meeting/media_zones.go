package meeting

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// Media stores suggested intervals, user-confirmed video zones, and advertisements inside confirmed zones.
type Media struct {
	Candidates []MediaRange `json:"candidates,omitempty"`
	Zones      []MediaRange `json:"zones,omitempty"`
	Ads        []MediaRange `json:"ads,omitempty"`
}

// MediaRange is a stretch of the meeting, in ms.
type MediaRange struct {
	StartMS int64 `json:"start"`
	EndMS   int64 `json:"end"`
}

// ParseMedia reads a stored Media; anything else is no zones.
func ParseMedia(raw string) Media {
	var md Media
	if strings.TrimSpace(raw) != "" {
		_ = json.Unmarshal([]byte(raw), &md)
	}
	return md
}

func (md Media) spans(rs []MediaRange) []span {
	out := make([]span, len(rs))
	for i, r := range rs {
		out[i] = span{time.Duration(r.StartMS) * time.Millisecond, time.Duration(r.EndMS) * time.Millisecond}
	}
	return out
}

// Video says whether a line is the video's: a system-track line at least
// half inside a zone. The microphone is never a video's.
func (md Media) Video(src store.SegmentSource, startMS, endMS int64) bool {
	return src == store.SegmentSystem && len(md.Zones) > 0 &&
		inSpans(md.spans(md.Zones), time.Duration(startMS)*time.Millisecond, time.Duration(endMS)*time.Millisecond)
}

// Zone is the 1-based number of the zone a video's line is in; 0 for a
// line that is not a video's.
func (md Media) Zone(src store.SegmentSource, startMS, endMS int64) int {
	if !md.Video(src, startMS, endMS) {
		return 0
	}
	start, end := time.Duration(startMS)*time.Millisecond, time.Duration(endMS)*time.Millisecond
	for i, z := range md.spans(md.Zones) {
		if inSpans([]span{z}, start, end) {
			return i + 1
		}
	}
	return 0
}

// Ad says whether a video's line was taken for an advertisement.
func (md Media) Ad(src store.SegmentSource, startMS, endMS int64) bool {
	return md.Video(src, startMS, endMS) &&
		inSpans(md.spans(md.Ads), time.Duration(startMS)*time.Millisecond, time.Duration(endMS)*time.Millisecond)
}

func rangesOf(spans []span) []MediaRange {
	out := make([]MediaRange, len(spans))
	for i, s := range spans {
		out[i] = MediaRange{s.Start.Milliseconds(), s.End.Milliseconds()}
	}
	return out
}

// writeZones stores suggestions only: mixed system audio cannot identify a speaker's source.
func (m *Manager) writeZones(ctx context.Context, id string) {
	spans := m.zones.take(id)
	if len(spans) == 0 {
		return
	}
	m.mediaEditMu.Lock()
	mt, _, err := m.cfg.Store.Meeting(ctx, id)
	if err != nil {
		m.mediaEditMu.Unlock()
		m.warn("video candidates: " + err.Error())
		return
	}
	md := ParseMedia(mt.Media)
	md.Candidates = rangesOf(spans)
	err = m.saveMedia(ctx, mt.Seq, md)
	m.mediaEditMu.Unlock()
	if err != nil {
		m.warn("video candidates: " + err.Error())
	} else if m.cfg.Updated != nil {
		m.cfg.Updated(id)
	}
}

func (m *Manager) saveMedia(ctx context.Context, seq int64, md Media) error {
	raw, err := json.Marshal(md)
	if err != nil {
		return err
	}
	return m.cfg.Store.SetMeetingMedia(ctx, seq, string(raw))
}

// ConfirmZone applies a suggestion only after the user reviews its system-track lines.
func (m *Manager) ConfirmZone(ctx context.Context, id string, startMS int64) error {
	m.mediaEditMu.Lock()
	mt, segs, err := m.cfg.Store.Meeting(ctx, id)
	if err != nil {
		m.mediaEditMu.Unlock()
		return err
	}
	md := ParseMedia(mt.Media)
	index := slices.IndexFunc(md.Candidates, func(zone MediaRange) bool { return zone.StartMS == startMS })
	if index < 0 {
		m.mediaEditMu.Unlock()
		return nil
	}
	zone := md.Candidates[index]
	md.Candidates = slices.Delete(md.Candidates, index, index+1)
	md.Zones = append(md.Zones, zone)
	sort.Slice(md.Zones, func(i, j int) bool { return md.Zones[i].StartMS < md.Zones[j].StartMS })
	err = m.saveMedia(ctx, mt.Seq, md)
	m.mediaEditMu.Unlock()
	if err != nil {
		return err
	}
	if m.cfg.Updated != nil {
		m.cfg.Updated(id)
	}
	var lines []store.MeetingSegment
	confirmed := Media{Zones: []MediaRange{zone}}
	for _, segment := range segs {
		if strings.TrimSpace(segment.Text) != "" && confirmed.Video(segment.Source, segment.StartMS, segment.EndMS) {
			lines = append(lines, segment)
		}
	}
	if len(lines) > 0 && m.cfg.LLM != nil {
		chat, chatErr := m.cfg.LLM(ctx, m.cfg.Settings().LLM)
		if chatErr == nil {
			ads, adsErr := pickAds(ctx, chat, lines)
			if adsErr == nil {
				// Re-read under the edit lock; a late response must not restore a dismissed zone.
				m.mediaEditMu.Lock()
				current, _, readErr := m.cfg.Store.Meeting(ctx, id)
				if readErr == nil {
					currentMedia := ParseMedia(current.Media)
					if slices.Contains(currentMedia.Zones, zone) {
						for _, segment := range lines {
							if ads[segment.Idx] {
								currentMedia.Ads = append(currentMedia.Ads, MediaRange{segment.StartMS, segment.EndMS})
							}
						}
						readErr = m.saveMedia(ctx, current.Seq, currentMedia)
					}
				}
				m.mediaEditMu.Unlock()
				if readErr != nil {
					return readErr
				}
			} else {
				m.warn("video ads: " + adsErr.Error())
			}
		} else {
			m.warn("video ads: " + chatErr.Error())
		}
	}
	if m.cfg.LLM != nil {
		return m.GenerateMeetingSummary(ctx, id)
	}
	return nil
}

const adsPrompt = `During a meeting the participants played a video. The user message is a JSON array of the lines speech recognition heard from it: [{"i": number, "text": "..."}].
Which lines are an advertisement or a sponsor message inserted in the video, rather than the video's own content? Judge only from the text: a sudden change of subject to selling something, a brand's slogan, a bank's or an app's promotion.
Answer with only a JSON array of their i, such as [4, 5]; [] when there is none.`

// pickAds asks which of a video's lines are advertisements.
func pickAds(ctx context.Context, chat SummaryChat, lines []store.MeetingSegment) (map[int]bool, error) {
	in := make([]correctLine, len(lines))
	for i, s := range lines {
		in[i] = correctLine{I: s.Idx, Text: s.Text}
	}
	user, err := json.Marshal(in)
	if err != nil {
		return nil, err
	}
	zero := 0.0
	resp, err := chat.Chat(ctx, llm.Request{Temperature: &zero, Messages: []llm.Message{
		{Role: llm.System, Content: adsPrompt},
		{Role: llm.User, Content: string(user)},
	}})
	if err != nil {
		return nil, err
	}
	raw := resp.Text
	start, end := strings.IndexByte(raw, '['), strings.LastIndexByte(raw, ']')
	if start < 0 || end < start {
		return nil, fmt.Errorf("no list in the answer")
	}
	var ids []int
	if err := json.Unmarshal([]byte(raw[start:end+1]), &ids); err != nil {
		return nil, err
	}
	asked := map[int]bool{}
	for _, s := range lines {
		asked[s.Idx] = true
	}
	out := map[int]bool{}
	for _, i := range ids {
		if asked[i] {
			out[i] = true
		}
	}
	return out, nil
}

// videoLabel stands for a video's lines in the transcript the language
// model reads: not a participant.
const videoLabel = "[Video]"

// videoRule tells the summary what videoLabel's lines are.
const videoRule = `Lines marked ` + videoLabel + ` are the sound of a video the participants played, not anyone in the meeting. Summarize what the video said in a short part of its own, separate from the discussion; attribute nothing in it to a participant, and take no action items from it.`

// mediaRecord is TranscriptRecord for a meeting with zones: a video's
// lines speak as videoLabel, its advertisements are left out. Without
// zones it is TranscriptRecord.
func mediaRecord(segs []Segment, names map[string]string, md Media) string {
	if len(md.Zones) == 0 {
		return TranscriptRecord(segs, names)
	}
	lines := make([]string, 0, len(segs))
	for _, seg := range segs {
		text := strings.TrimSpace(seg.Text)
		if text == "" {
			continue
		}
		src, start, end := store.SegmentMic, seg.Start.Milliseconds(), seg.End.Milliseconds()
		if seg.Source == SourceSystem {
			src = store.SegmentSystem
		}
		switch {
		case md.Ad(src, start, end):
			continue
		case md.Video(src, start, end):
			lines = append(lines, videoLabel+"："+text)
		default:
			lines = append(lines, SpeakerLabel(seg.Speaker, names)+"："+text)
		}
	}
	return strings.TrimSpace(strings.Join(lines, "\n"))
}

// DismissZone takes back the zone of meeting id that starts at startMS
// ("Not a video"): its lines are the meeting's again, as recognised, and
// the summary is written again without it.
func (m *Manager) DismissZone(ctx context.Context, id string, startMS int64) error {
	m.mediaEditMu.Lock()
	mt, _, err := m.cfg.Store.Meeting(ctx, id)
	if err != nil {
		m.mediaEditMu.Unlock()
		return err
	}
	md := ParseMedia(mt.Media)
	changed := false
	confirmedChanged := false
	md.Candidates = slices.DeleteFunc(md.Candidates, func(zone MediaRange) bool {
		match := zone.StartMS == startMS
		changed = changed || match
		return match
	})
	md.Zones = slices.DeleteFunc(md.Zones, func(zone MediaRange) bool {
		if zone.StartMS != startMS {
			return false
		}
		changed = true
		confirmedChanged = true
		md.Ads = slices.DeleteFunc(md.Ads, func(ad MediaRange) bool { return ad.EndMS > zone.StartMS && ad.StartMS < zone.EndMS })
		return true
	})
	if changed {
		err = m.saveMedia(ctx, mt.Seq, md)
	}
	m.mediaEditMu.Unlock()
	if err != nil || !changed {
		return err
	}
	if m.cfg.Updated != nil {
		m.cfg.Updated(id)
	}
	if confirmedChanged && m.cfg.LLM != nil {
		return m.GenerateMeetingSummary(ctx, id)
	}
	return nil
}

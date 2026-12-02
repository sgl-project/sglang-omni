package meeting

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// Media is a meeting's video zones as stored (store.Meeting.Media): the
// stretches where other apps' sound filled the system track (media.go),
// and inside them the lines the language model took for advertisements.
// Times are the meeting's, so a new final pass keeps them right.
type Media struct {
	Zones []MediaRange `json:"zones,omitempty"`
	Ads   []MediaRange `json:"ads,omitempty"`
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

// writeZones files the zones measured during meeting id, if any, then has
// the language model pick the advertisements among their lines. Best
// effort: a failure leaves the zones without ads, or no zones.
func (m *Manager) writeZones(ctx context.Context, id string) {
	spans := m.zones.take(id)
	if len(spans) == 0 {
		return
	}
	mt, segs, err := m.cfg.Store.Meeting(ctx, id)
	if err != nil {
		return
	}
	md := Media{Zones: rangesOf(spans)}
	save := func() {
		if b, err := json.Marshal(md); err == nil {
			if err := m.cfg.Store.SetMeetingMedia(ctx, mt.Seq, string(b)); err != nil {
				m.warn("video zones: " + err.Error())
			}
		}
	}
	save()
	var lines []store.MeetingSegment
	for _, s := range segs {
		if strings.TrimSpace(s.Text) != "" && md.Video(s.Source, s.StartMS, s.EndMS) {
			lines = append(lines, s)
		}
	}
	if len(lines) == 0 || m.cfg.LLM == nil {
		return
	}
	chat, err := m.cfg.LLM(ctx, m.cfg.Settings().LLM)
	if err != nil {
		return
	}
	ads, err := pickAds(ctx, chat, lines)
	if err != nil {
		m.warn("video zones: " + err.Error())
		return
	}
	for _, s := range lines {
		if ads[s.Idx] {
			md.Ads = append(md.Ads, MediaRange{s.StartMS, s.EndMS})
		}
	}
	if len(md.Ads) > 0 {
		save()
	}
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
	mt, _, err := m.cfg.Store.Meeting(ctx, id)
	if err != nil {
		return err
	}
	md := ParseMedia(mt.Media)
	var kept Media
	for _, z := range md.Zones {
		if z.StartMS == startMS {
			for _, a := range md.Ads {
				if a.EndMS <= z.StartMS || a.StartMS >= z.EndMS {
					kept.Ads = append(kept.Ads, a)
				}
			}
			continue
		}
		kept.Zones = append(kept.Zones, z)
	}
	if len(kept.Zones) == len(md.Zones) {
		return nil
	}
	if len(kept.Zones) == 0 {
		kept.Ads = nil
	}
	raw := ""
	if len(kept.Zones) > 0 {
		b, err := json.Marshal(kept)
		if err != nil {
			return err
		}
		raw = string(b)
	}
	if err := m.cfg.Store.SetMeetingMedia(ctx, mt.Seq, raw); err != nil {
		return err
	}
	if strings.TrimSpace(mt.Summary) != "" && m.cfg.LLM != nil {
		return m.GenerateMeetingSummary(ctx, id)
	}
	return nil
}

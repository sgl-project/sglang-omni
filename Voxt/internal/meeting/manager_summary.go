package meeting

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// GenerateMeetingSummary loads segments and writes a summary on the meeting row.
func (m *Manager) GenerateMeetingSummary(ctx context.Context, meetingID string) error {
	m.mu.Lock()
	activeID := m.id
	m.mu.Unlock()
	if meetingID == "" {
		return fmt.Errorf("meeting: missing id")
	}
	mt, segs, err := m.cfg.Store.Meeting(ctx, meetingID)
	if err != nil {
		return err
	}
	if m.cfg.LLM == nil {
		return fmt.Errorf("meeting: no language model")
	}
	chat, err := m.cfg.LLM(ctx, m.cfg.Settings().LLM)
	if err != nil {
		return err
	}
	names := speakerNames(mt.Speakers)
	live := make([]Segment, 0, len(segs))
	for _, row := range segs {
		live = append(live, storeSegmentToMeeting(row))
	}
	byStart := slices.Clone(live)
	slices.SortStableFunc(byStart, func(a, b Segment) int { return int(a.Start - b.Start) })
	done, used := m.liveWindows(meetingID, byStart)
	rest := live[:0:0] // in the order it was said: the store keeps each track's lines together
	for _, s := range byStart {
		if !used[keyOf(s)] {
			rest = append(rest, s)
		}
	}
	record := TranscriptRecord(rest, names)
	tpl := m.cfg.Settings().Prompt
	mainLang := m.mainLanguage()
	if activeID == meetingID {
		m.mu.Lock()
		m.state = StateFinishing
		m.snap.State = StateFinishing
		m.snap.Stage = StageSummary
		s := m.snap
		m.mu.Unlock()
		m.notify(s)
	}
	window := settings.Or(m.cfg.tuning().SummaryWindowWords, summaryWindowWords)
	var sum Summary
	if m.cfg.tuning().SummarySeparate {
		sum, err = summaryAfter(ctx, chat, tpl, mainLang, windowOutputs(done), record, window, m.cfg.together())
	} else if out, ok := m.aheadSummary(ctx, meetingID, len(done), record); ok {
		sum, err = ParseSummary(out)
		if m.cfg.Log != nil {
			m.cfg.Log("meeting summary taken from the one asked ahead of the end")
		}
	} else {
		sum, err = summaryInTurns(ctx, chat, tpl, mainLang, windowTurns(done), record, window)
		if c := llm.Code(err); c == llm.CodeContextLength || c == llm.CodeBadRequest {
			// One window at a time, then joined: no request holds more than a window.
			sum, err = summaryAfter(ctx, chat, tpl, mainLang, windowOutputs(done), record, window, m.cfg.together())
		}
	}
	if err != nil {
		if activeID == meetingID {
			m.mu.Lock()
			m.state = StateDone
			m.snap.State = StateDone
			m.snap.Stage = ""
			m.mu.Unlock()
			m.notify(m.Current())
		}
		return err
	}
	blob, err := sum.EncodeJSON()
	if err != nil {
		return err
	}
	mt.Title = sum.Title
	mt.Summary = blob
	if err := m.cfg.Store.UpdateMeeting(ctx, mt); err != nil {
		return err
	}
	if activeID == meetingID {
		m.mu.Lock()
		m.state = StateDone
		m.snap.State = StateDone
		m.snap.Stage = ""
		m.mu.Unlock()
		m.notify(m.Current())
	}
	return nil
}

func speakerNames(raw string) map[string]string {
	out := map[string]string{}
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return out
	}
	_ = json.Unmarshal([]byte(raw), &out)
	return out
}

func storeSegmentToMeeting(row store.MeetingSegment) Segment {
	return Segment{
		Source:      segmentSourceToMeeting(row.Source),
		Speaker:     row.Speaker,
		Start:       time.Duration(row.StartMS) * time.Millisecond,
		End:         time.Duration(row.EndMS) * time.Millisecond,
		Text:        row.Text,
		Translation: row.Translation,
		Final:       row.Final,
		StoreIdx:    row.Idx,
	}
}

func segmentSourceToMeeting(src store.SegmentSource) Source {
	if src == store.SegmentSystem {
		return SourceSystem
	}
	return SourceMic
}

// transcriptLanguage stands in for an unset main language, so a meeting
// held in Chinese is not summarized in a fixed English (#4011).
const transcriptLanguage = "the language most of the transcript is in"

// mainLanguage is the language summaries and follow-up answers are written in.
func (m *Manager) mainLanguage() string {
	if m.cfg.MainLanguage != nil {
		if v := strings.TrimSpace(m.cfg.MainLanguage()); v != "" {
			return v
		}
	}
	return transcriptLanguage
}

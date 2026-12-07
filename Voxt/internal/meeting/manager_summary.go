package meeting

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// GenerateMeetingSummary loads segments and writes a summary on the meeting row.
func (m *Manager) GenerateMeetingSummary(ctx context.Context, meetingID string) error {
	if meetingID == "" {
		return fmt.Errorf("meeting: missing id")
	}
	m.mu.Lock()
	activeID := m.id
	// A summary asked again (not the one after a meeting, already marked)
	// shows as being written too, until it comes or fails.
	_, marked := m.summarizing[meetingID]
	if !marked {
		if m.summarizing == nil {
			m.summarizing = map[string]time.Time{}
		}
		m.summarizing[meetingID] = m.cfg.Now()
	}
	m.mu.Unlock()
	if !marked {
		defer func() {
			m.mu.Lock()
			delete(m.summarizing, meetingID)
			m.mu.Unlock()
		}()
		if m.cfg.Updated != nil {
			m.cfg.Updated(meetingID)
		}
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
	// in the order it was said: the store keeps each track's lines together
	slices.SortStableFunc(live, func(a, b Segment) int { return int(a.Start - b.Start) })
	record := TranscriptRecord(live, names)
	tpl := m.cfg.Settings().Prompt
	if strings.TrimSpace(tpl) == "" {
		tpl = DefaultSummaryPrompt
	}
	var length time.Duration
	for _, s := range live {
		length = max(length, s.End)
	}
	tpl = strings.ReplaceAll(tpl, VarSummaryChars, strconv.Itoa(SummaryChars(length)))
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
	// The whole meeting in one request: windows summarised on their own and
	// joined, or as turns, lose its start (behavior.md 5.31c). Only a
	// transcript the model cannot take goes window by window.
	var draft func(string)
	if show := m.cfg.SummaryDraft; show != nil {
		draft = func(text string) { show(meetingID, partialSummary(text)) }
	}
	// A local server may cut a long prompt to its context without an error
	// (Ollama's default does), and the summary would miss the start: it
	// gets windows from the outset.
	window := settings.Or(m.cfg.tuning().SummaryWindowWords, summaryWindowWords)
	local := m.cfg.LLMIsLocal != nil && m.cfg.LLMIsLocal(m.cfg.Settings().LLM)
	first := wholeMeeting
	if local {
		first = window
	}
	sum, err := generateSummary(ctx, chat, tpl, mainLang, record, first, m.cfg.together(), draft)
	if c := llm.Code(err); !local && (c == llm.CodeContextLength || c == llm.CodeBadRequest) {
		sum, err = generateSummary(ctx, chat, tpl, mainLang, record, window, m.cfg.together(), draft)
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

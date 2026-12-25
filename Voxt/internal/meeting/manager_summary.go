package meeting

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"
	"time"
	"unicode"

	"github.com/sgl-project/sglang-omni/Voxt/internal/lang"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// GenerateMeetingSummary loads segments and writes a summary on the meeting row.
func (m *Manager) GenerateMeetingSummary(ctx context.Context, meetingID string) error {
	return m.generateMeetingSummary(ctx, meetingID, nil)
}

// generateMeetingSummary is GenerateMeetingSummary going on from the
// summary asked while the meeting recorded (ls, nil for none).
func (m *Manager) generateMeetingSummary(ctx context.Context, meetingID string, ls *liveSummary) error {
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
	if m.cfg.Settings().ExcludeVoiceInputs {
		// Earlier live notes may have been requested before the option changed.
		if ls != nil {
			ls.cancel()
			ls = nil
		}
		original := len(segs)
		segs, err = summaryRows(segs, mt.VoiceInputs)
		if err != nil {
			return fmt.Errorf("meeting voice input intervals: %w", err)
		}
		if original > 0 && len(segs) == 0 {
			// Do not send an empty prompt or keep an earlier unfiltered summary.
			mt.Summary, mt.Title = "", ""
			return m.cfg.Store.UpdateMeeting(ctx, mt)
		}
	}
	if m.cfg.LLM == nil {
		return fmt.Errorf("meeting: no language model")
	}
	chat, err := m.cfg.LLM(ctx, m.cfg.Settings().LLM)
	if err != nil {
		return err
	}
	names := speakerNames(mt.Speakers)
	live := chronologicalTranscript(segs)
	record := TranscriptRecord(live, names)
	tpl := m.cfg.Settings().Prompt
	var length time.Duration
	for _, s := range live {
		length = max(length, s.End)
	}
	tuning := m.cfg.tuning()
	chars := settings.Or(tuning.SummaryChars, SummaryChars(length))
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
	window := settings.Or(tuning.SummaryWindowWords, summaryWindowWords)
	local := m.cfg.LLMIsLocal != nil && m.cfg.LLMIsLocal(m.cfg.Settings().LLM)
	first := wholeMeeting
	if local || tuning.SummaryInWindows {
		first = window
	}
	sum, went := ls.finish(ctx, chat, live, names, chars, draft)
	if ls != nil && ls.mode != summaryLiveWarm && !went && m.cfg.Log != nil {
		m.cfg.Log("meeting summary: the parts asked while it recorded are not used, the whole meeting is asked")
	}
	if !went {
		mainLang := m.mainLanguage(live)
		sum, err = generateSummary(ctx, chat, tpl, mainLang, record, first, m.cfg.together(), chars, draft)
		// A model with a small context refuses a window too: halve it, down
		// to an eighth (a plain 400 may be about something else).
		for w, i := window, 0; tooLong(err) && w > 0 && i < 4; w, i = w/2, i+1 {
			if w < first {
				sum, err = generateSummary(ctx, chat, tpl, mainLang, record, w, m.cfg.together(), chars, draft)
			}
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

func chronologicalTranscript(segs []store.MeetingSegment) []Segment {
	live := make([]Segment, 0, len(segs))
	for _, row := range segs {
		live = append(live, storeSegmentToMeeting(row))
	}
	// The store returns insertion order, including turns recovered after recording.
	slices.SortStableFunc(live, bySegmentStart)
	return live
}

func speakerNames(raw string) map[string]string {
	out := map[string]string{}
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return out
	}
	_ = json.Unmarshal([]byte(raw), &out)
	// SQLite keeps explicit clears so a pending save cannot restore an old name.
	maps.DeleteFunc(out, func(_ string, name string) bool { return strings.TrimSpace(name) == "" })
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

// transcriptLanguage stands in for an unset main language when the
// transcript's language cannot be told from its text (#4011).
const transcriptLanguage = "the language most of the transcript is in"

// mainLanguage is the language summaries and follow-up answers are written
// in: the user's main language, else the meeting's spoken language, else
// the one most of the transcript is in, named. Left to the model, an
// English meeting with "Same as the app" got a Chinese summary (12-03):
// the prompt's Chinese examples pulled it there.
func (m *Manager) mainLanguage(segs []Segment) string {
	if m.cfg.MainLanguage != nil {
		if v := strings.TrimSpace(m.cfg.MainLanguage()); v != "" {
			return v
		}
	}
	if m.cfg.Settings != nil {
		if l, ok := lang.Lookup(m.cfg.Settings().Lang); ok {
			return l.Name
		}
	}
	if code := writtenLanguage(segs); code != "" {
		if l, ok := lang.Lookup(code); ok {
			return l.Name
		}
	}
	return transcriptLanguage
}

// Shared words like Portuguese "do" and Dutch "we" and "is" can make
// a short opening look English before the meeting gets going.
var englishWords = map[string]bool{
	"the": true, "and": true, "that": true, "this": true, "with": true,
	"have": true, "are": true, "you": true, "for": true, "will": true,
}

// writtenLanguage is the language most of segs is written in, "zh", "ja",
// "ko" or "en", by script: one Han, kana or Hangul character counts as one
// word. "" when no language has most of the text, or Latin text does not
// read as English.
func writtenLanguage(segs []Segment) string {
	var han, kana, hangul, latin, english int
	for _, seg := range segs {
		word := false
		var w strings.Builder
		flush := func() {
			if word {
				latin++
				if englishWords[strings.ToLower(w.String())] {
					english++
				}
			}
			word = false
			w.Reset()
		}
		for _, r := range seg.Text {
			switch {
			case unicode.Is(unicode.Han, r):
				flush()
				han++
			case unicode.In(r, unicode.Hiragana, unicode.Katakana):
				flush()
				kana++
			case unicode.Is(unicode.Hangul, r):
				flush()
				hangul++
			case unicode.IsLetter(r) || (word && r == '\''):
				word = true
				w.WriteRune(r)
			default:
				flush()
			}
		}
		flush()
	}
	cjk := han + kana + hangul
	total := cjk + latin
	switch {
	case total == 0:
		return ""
	case 2*cjk > total && 5*kana >= cjk:
		return "ja"
	case 2*cjk > total && 2*hangul > cjk:
		return "ko"
	case 2*cjk > total && 2*han > cjk:
		return "zh"
	case 2*latin > total && 10*english >= latin:
		return "en"
	}
	return ""
}

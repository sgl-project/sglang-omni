package meeting

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"time"
	"unicode"

	"github.com/sgl-project/sglang-omni/Voxt/internal/lang"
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
	record := TranscriptRecord(live, names)
	tpl := m.cfg.Settings().Prompt
	mainLang := m.mainLanguage(live)
	if activeID == meetingID {
		m.mu.Lock()
		m.state = StateFinishing
		m.snap.State = StateFinishing
		m.snap.Stage = StageSummary
		s := m.snap
		m.mu.Unlock()
		m.notify(s)
	}
	sum, err := GenerateSummary(ctx, chat, tpl, mainLang, record)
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

// englishWords are common English words; Latin text without enough of
// them may be French or Spanish, which writtenLanguage leaves unnamed.
var englishWords = map[string]bool{
	"the": true, "and": true, "to": true, "of": true, "a": true, "is": true, "it": true,
	"that": true, "we": true, "you": true, "i": true, "in": true, "for": true, "this": true,
	"on": true, "be": true, "so": true, "do": true, "have": true, "will": true, "are": true,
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

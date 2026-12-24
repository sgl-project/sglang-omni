package meeting

import (
	"encoding/json"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// voiceInputs uses the meeting clock (pauses excluded). Persist only offsets,
// never the session ID, selection, recognized command or a speaker profile.
type voiceInputs struct {
	active string
	start  int64
	spans  [][2]int64
}

// VoiceInput marks the microphone portion of a dictation or task, excluding
// recognition and agent execution. An unrelated session cannot end it.
func (m *Manager) VoiceInput(meetingID, sessionID string, recording bool, stopped time.Time) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if sessionID == "" || m.id != meetingID || m.state != StateRecording || m.timeline == nil {
		return
	}
	v := &m.inputs
	at := m.timeline.Elapsed()
	if recording {
		if m.tracks[SourceMic] == nil || v.active == sessionID {
			return
		}
		v.active, v.start = sessionID, at.Milliseconds()
	} else if v.active == sessionID {
		// The UI may get the stop notification after the user resumed speaking.
		if !stopped.IsZero() {
			at -= max(0, m.cfg.Now().Sub(stopped))
		}
		v.end(at)
	}
}

func (v *voiceInputs) end(at time.Duration) {
	if v.active != "" && at.Milliseconds() > v.start {
		v.spans = append(v.spans, [2]int64{v.start, at.Milliseconds()})
	}
	v.active = ""
}

func (v *voiceInputs) encoded() string {
	if len(v.spans) == 0 {
		return ""
	}
	b, _ := json.Marshal(v.spans) // fixed-size integer pairs are always encodable
	return string(b)
}

// Filter the summary's input only. Never trim text on a time estimate.
// A final ASR chunk may include silence at either end. Require at least
// 90% overlap as well, so a short adjacent utterance stays in the minutes.
func summaryRows(rows []store.MeetingSegment, raw string) ([]store.MeetingSegment, error) {
	if raw == "" {
		return rows, nil
	}
	var spans [][2]int64
	if err := json.Unmarshal([]byte(raw), &spans); err != nil {
		return nil, err
	}
	keep := make([]store.MeetingSegment, 0, len(rows))
	for _, r := range rows {
		omit := false
		if r.Source == store.SegmentMic && r.Speaker == "me" && r.StartMS >= 0 && r.EndMS > r.StartMS {
			for _, s := range spans {
				if s[0] < 0 || s[1] <= s[0] {
					continue
				}
				pad := int64(0)
				if r.Final {
					pad = 250
				}
				left, right := max(0, s[0]-r.StartMS), max(0, r.EndMS-s[1])
				if left <= pad && right <= pad && left+right <= (r.EndMS-r.StartMS)/10 {
					omit = true
					break
				}
			}
		}
		if !omit {
			keep = append(keep, r)
		}
	}
	return keep, nil
}

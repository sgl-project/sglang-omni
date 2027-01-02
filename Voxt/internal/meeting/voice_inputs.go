package meeting

import (
	"encoding/json"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// The personal recorder reports wall times. The transcript uses positions
// in mic.wav, which can start late and contain silence added by the archive.
type voiceInputs struct {
	active           string
	base, start, end time.Duration
	captured         time.Time
	pending          []inputBoundary
	spans            [][2]int64
}

type inputBoundary struct {
	when    time.Time
	opening bool
}

// VoiceInput marks personal recording only, excluding recognition and execution.
func (m *Manager) VoiceInput(meetingID, sessionID string, recording bool, when time.Time) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if sessionID == "" || m.id != meetingID || (m.state != StateRecording && m.state != StatePaused) {
		return
	}
	v := &m.inputs
	if recording {
		if v.active == sessionID || m.state == StateRecording && m.tracks[SourceMic] == nil {
			return
		}
		v.active = sessionID
	} else if v.active == sessionID {
		v.active = ""
	} else {
		return
	}
	// During a pause only the owner matters. Resume opens its next span
	// after the archive has padded the tracks to the same length.
	if m.state == StatePaused {
		return
	}
	if when.IsZero() {
		when = m.cfg.Now()
	}
	v.pending = append(v.pending, inputBoundary{when: when, opening: recording})
	v.resolve(false)
}

// A busy transcriber can leave PCM queued past a UI notification. Wait
// for the archive to catch up, using capture time rather than write time.
func (v *voiceInputs) micFrame(samples int64, captured time.Time) {
	v.end = time.Duration(samples) * time.Second / asr.SampleRate
	v.captured = captured
	v.resolve(false)
}

func (v *voiceInputs) resolve(drained bool) {
	for len(v.pending) > 0 {
		b := v.pending[0]
		if !drained && b.when.After(v.captured) {
			return
		}
		at := max(v.base, v.end-max(0, v.captured.Sub(b.when)))
		if b.opening {
			v.start = at
		} else {
			v.save(at)
		}
		v.pending = v.pending[1:]
	}
}

func (v *voiceInputs) save(at time.Duration) {
	if at.Milliseconds() > v.start.Milliseconds() {
		v.spans = append(v.spans, [2]int64{v.start.Milliseconds(), at.Milliseconds()})
	}
}

func (v *voiceInputs) closePeriod() {
	v.resolve(true)
	if v.active != "" {
		v.save(v.end)
	}
	v.base, v.start, v.captured = v.end, v.end, time.Time{}
}

func (v *voiceInputs) resume(samples int64) {
	v.end = time.Duration(samples) * time.Second / asr.SampleRate
	v.base, v.start = v.end, v.end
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

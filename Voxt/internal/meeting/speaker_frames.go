package meeting

import (
	"context"
	"maps"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/speaker"
)

// speakerHold is the clear speech a voice needs before it gets a number and a
// colour. Short replies ("yes", "I can hear you") from many people stay
// "Others", so they do not use up numbers; the voice's earlier lines get its
// number once it has spoken this long.
const speakerHold = 3 * time.Second

// speakerTentative is how long a voice without its number keeps a tentative
// one after it was last heard: a short reply ("yes") goes back to Others.
const speakerTentative = 20 * time.Second

type acousticSpeakers struct {
	frames []speaker.Frame
	slots  map[int]string
	heard  map[int]time.Duration
	// first and last are when each slot was first and last heard clearly.
	first map[int]time.Duration
	last  map[int]time.Duration
	until time.Duration
}

func voiceSlot(scores [8]float32) int {
	best, next := 0, float32(0)
	for i := 1; i < len(scores); i++ {
		if scores[i] > scores[best] {
			next = scores[best]
			best = i
		} else {
			next = max(next, scores[i])
		}
	}
	// Do not attach a single person's colour to overlapping or uncertain speech.
	if scores[best] < 0.7 || next >= 0.35 {
		return -1
	}
	return best
}

func (v *acousticSpeakers) add(frames []speaker.Frame) {
	if v.slots == nil {
		v.slots = map[int]string{}
		v.heard = map[int]time.Duration{}
		v.first = map[int]time.Duration{}
		v.last = map[int]time.Duration{}
	}
	for _, f := range frames {
		if f.End <= f.Start || f.Start < v.until {
			continue
		}
		v.frames = append(v.frames, f)
		v.until = f.End
		slot := voiceSlot(f.Scores)
		if slot >= 0 {
			if _, ok := v.first[slot]; !ok {
				v.first[slot] = f.Start
			}
			v.last[slot] = f.End
		}
		if slot >= 0 && v.slots[slot] == "" {
			v.heard[slot] += f.End - f.Start
			if v.heard[slot] >= speakerHold {
				v.slots[slot] = "s" + strconv.Itoa(len(v.slots)+1)
			}
		}
	}
	// Trim in batches, not by copying a ten-minute history every update.
	if len(v.frames) == 0 || v.frames[0].End >= v.until-11*time.Minute {
		return
	}
	first := 0
	for first < len(v.frames) && v.frames[first].End < v.until-10*time.Minute {
		first++
	}
	if first > 0 {
		v.frames = slices.Clone(v.frames[first:])
	}
}

// forRange is the number of the voice a line belongs to ("s2"), or "".
func (v *acousticSpeakers) forRange(start, end time.Duration) string {
	if id, tentative := v.labelFor(start, end); !tentative {
		return id
	}
	return ""
}

// labelFor is the voice a line belongs to. Among the line's clearly heard
// frames, one voice must have 80%, and those frames must cover a quarter of
// its speech (0.3 s at least): the model is often unsure at a meeting's start
// or a voice's first words, and its unsure frames do not count against the
// voice it is sure of. A voice without its number yet gives a tentative one
// ("~3", shown as Speaker 3) while it was heard in the last speakerTentative.
func (v *acousticSpeakers) labelFor(start, end time.Duration) (string, bool) {
	if end <= start || end > v.until {
		return "", false
	}
	totals := map[int]time.Duration{}
	var voiced, sure time.Duration
	first := sort.Search(len(v.frames), func(i int) bool { return v.frames[i].End > start })
	for _, f := range v.frames[first:] {
		if f.Start >= end {
			break
		}
		dur := min(f.End, end) - max(f.Start, start)
		if dur <= 0 {
			continue
		}
		peak := slices.Max(f.Scores[:])
		if peak < 0.5 {
			continue
		} // silence is not a competing identity
		voiced += dur
		if slot := voiceSlot(f.Scores); slot >= 0 {
			totals[slot] += dur
			sure += dur
		}
	}
	if voiced < 240*time.Millisecond || sure < max(300*time.Millisecond, voiced/4) {
		return "", false
	}
	for slot, duration := range totals {
		if duration*5 < sure*4 {
			continue
		}
		if id := v.slots[slot]; id != "" {
			return id, false
		}
		if v.last[slot] >= v.until-speakerTentative {
			return "~" + strconv.Itoa(v.tentativeNumber(slot)), true
		}
		return "", false
	}
	return "", false
}

// tentativeNumber is the number slot would get next: after the numbered
// voices and the other waiting voices first heard before it.
func (v *acousticSpeakers) tentativeNumber(slot int) int {
	n := len(v.slots) + 1
	for other, at := range v.first {
		if other != slot && v.slots[other] == "" && v.last[other] >= v.until-speakerTentative &&
			(at < v.first[slot] || at == v.first[slot] && other < slot) {
			n++
		}
	}
	return n
}

// segmentSpeakerWriter changes only the speaker column; text corrections and
// translations cannot be overwritten by late audio classification.
type segmentSpeakerWriter interface {
	UpdateSegmentSpeakers(context.Context, int64, map[int]string) error
}

func (m *Manager) observeVoiceFrames(id string, frames []speaker.Frame) {
	m.mu.Lock()
	if m.id != id || m.voice == nil {
		m.mu.Unlock()
		return
	}
	m.acoustic.add(frames)
	labels := map[int]string{}
	segments := slices.Clone(m.snap.Segments)
	for i := range segments {
		seg := &segments[i]
		if seg.Source != SourceSystem || seg.Speaker != "" && !strings.HasPrefix(seg.Speaker, "~") {
			continue
		}
		id, tentative := m.acoustic.labelFor(seg.Start, seg.End)
		if tentative || id == "" {
			// Shown only: a tentative number is never stored, and goes
			// back to Others when its voice turns out a short reply.
			seg.Speaker = id
			continue
		}
		seg.Speaker = id
		labels[seg.StoreIdx] = id
		m.speakers.nameSegment(seg)
	}
	m.snap.Segments = segments
	m.snap.Speakers = maps.Clone(m.speakers.names)
	if m.state == StateRecording && m.snap.State == StateRecording && len(frames) > 0 {
		last := frames[len(frames)-1]
		m.snap.LiveSpeakers = map[Source]string{SourceMic: "me", SourceSystem: m.acoustic.slots[voiceSlot(last.Scores)]}
		m.snap.SpeakerAt = last.End
	}
	seq := m.seq
	snapshot := m.snap
	m.mu.Unlock()
	m.notify(snapshot)
	m.writeSpeakerLabels(seq, labels)
}

func (m *Manager) writeSpeakerLabels(seq int64, labels map[int]string) {
	if len(labels) == 0 {
		return
	}
	if writer, ok := m.cfg.Store.(segmentSpeakerWriter); ok {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		if err := writer.UpdateSegmentSpeakers(ctx, seq, labels); err != nil && m.cfg.Warn != nil {
			m.cfg.Warn("saving live speaker labels: " + err.Error())
		}
	}
}

func (m *Manager) speakerRun() *voiceRun {
	m.mu.Lock()
	defer m.mu.Unlock()
	accepting := m.snap.State == StateStarting || m.snap.State == StateRecording
	if accepting && m.voice == nil && m.cfg.SpeakerModel != nil && m.cfg.Settings().Speakers && m.mode.Diarize() {
		id := m.id
		m.voice = newVoiceRun(m.cfg.SpeakerModel, func(frames []speaker.Frame) { m.observeVoiceFrames(id, frames) }, m.cfg.Warn)
	}
	return m.voice
}

// stopVoiceLocked releases the classifier before meeting metadata is saved.
// The manager lock is released while its bounded worker shuts down.
func (m *Manager) stopVoiceLocked() {
	if m.voice == nil {
		return
	}
	r := m.voice
	m.voice = nil
	m.mu.Unlock()
	r.close()
	m.mu.Lock()
}

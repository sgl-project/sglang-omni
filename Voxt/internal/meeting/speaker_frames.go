package meeting

import (
	"context"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/speaker"
)

// speakerHold is the clear speech needed to persist a number. Short replies
// can have a preview but return to Others unless the voice speaks again.
const speakerHold = 3 * time.Second

const previewHold = 600 * time.Millisecond

// speakerTentative is how long a voice without its number keeps a tentative
// one after it was last heard: a short reply ("yes") goes back to Others.
const speakerTentative = 20 * time.Second

type acousticSpeakers struct {
	frames     []speaker.Frame
	slots      map[int]string
	heard      map[int]time.Duration
	numbers    map[int]string
	last       map[int]time.Duration
	until      time.Duration
	pausedAt   time.Duration
	acceptFrom time.Duration
	runSlot    int
	runStart   time.Duration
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

// A run can cross the hold and end inside a single classifier response.
// Keep that crossing only for this batch, without reserving a number yet.
func (v *acousticSpeakers) add(frames []speaker.Frame) (crossed int, at time.Duration) {
	crossed = -1
	if v.slots == nil {
		v.slots = map[int]string{}
		v.heard = map[int]time.Duration{}
		v.numbers = map[int]string{}
		v.last = map[int]time.Duration{}
	}
	for _, f := range frames {
		if f.End <= f.Start || f.Start < v.until || f.Start < v.acceptFrom {
			continue
		}
		slot := voiceSlot(f.Scores)
		// Silence may follow a crossing. A gap, another voice or even
		// uncertain speech invalidates it before publication.
		if crossed >= 0 && (f.Start != v.until || slot != crossed && slices.Max(f.Scores[:]) >= 0.35) {
			crossed = -1
		}
		if slot != v.runSlot || f.Start != v.until || v.runStart < v.pausedAt {
			v.runStart = f.Start
		}
		v.runSlot = slot
		threshold := v.runStart + previewHold
		if slot >= 0 && v.runStart >= v.pausedAt && f.Start < threshold && threshold <= f.End {
			crossed, at = slot, threshold
		}
		v.frames = append(v.frames, f)
		v.until = f.End
		if slot >= 0 {
			v.last[slot] = f.End
		}
		if slot >= 0 && v.slots[slot] == "" {
			v.heard[slot] += f.End - f.Start
			if v.heard[slot] >= speakerHold {
				v.slots[slot] = "s" + v.number(slot)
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
	return
}

func (v *acousticSpeakers) labelFor(start, end time.Duration) (string, bool) {
	slot := v.slotForRange(start, end)
	// A completed line needs less speech than a preview. Never reserve a number here.
	if n := v.numbers[slot]; n != "" && v.slots[slot] == "" && v.last[slot] >= v.until-speakerTentative {
		return "~" + n, true
	}
	return v.slots[slot], false
}

// slotForRange is the voice a line belongs to. Among the line's clearly heard
// frames, one voice must have 80%, and those frames must cover a quarter of
// its speech (0.3 s at least): the model is often unsure at a meeting's start
// or a voice's first words, and its unsure frames do not count against the
// voice it is sure of.
func (v *acousticSpeakers) slotForRange(start, end time.Duration) int {
	// Caption and classifier clocks can differ by one final frame. Never
	// credit that unsupported tail as speech or advance the live clock.
	if end > v.until && len(v.frames) > 0 {
		last := v.frames[len(v.frames)-1]
		if last.End == v.until && end-v.until <= last.End-last.Start {
			end = v.until
		}
	}
	if end <= start || end > v.until {
		return -1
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
		return -1
	}
	for slot, duration := range totals {
		if duration*5 >= sure*4 {
			return slot
		}
	}
	return -1
}

// Once shown, a number belongs to one model slot for the meeting. A gap
// after a short reply is preferable to showing that number on another voice.
func (v *acousticSpeakers) number(slot int) string {
	if v.numbers[slot] == "" {
		v.numbers[slot] = strconv.Itoa(len(v.numbers) + 1)
	}
	return v.numbers[slot]
}

func (v *acousticSpeakers) liveLabel() string {
	if v.runSlot < 0 || v.runStart < v.pausedAt || v.until-v.runStart < previewHold {
		return ""
	}
	return v.displayLabel(v.runSlot)
}

func (v *acousticSpeakers) displayLabel(slot int) string {
	if id := v.slots[slot]; id != "" {
		return id
	}
	return "~" + v.number(slot)
}

// segmentSpeakerWriter changes only the speaker column; text corrections and
// translations cannot be overwritten by late audio classification.
type segmentSpeakerWriter interface {
	UpdateSegmentSpeakers(context.Context, int64, map[int]string) error
}

func (m *Manager) observeVoiceFrames(id string, frames []speaker.Frame) {
	m.mu.Lock()
	// A request can finish after the user detached the classifier.
	tr := m.tracks[SourceSystem]
	if m.id != id || m.voice == nil || m.snap.SpeakerFailed || !m.mode.Diarize() || (tr != nil && tr.voice.Load() == nil) {
		m.mu.Unlock()
		return
	}
	before := m.acoustic.until
	crossed, at := m.acoustic.add(frames)
	if m.acoustic.until == before {
		m.mu.Unlock()
		return
	}
	if m.state == StateRecording && m.snap.State == StateRecording {
		label := m.acoustic.liveLabel()
		m.snap.SpeakerAt = m.acoustic.until
		if label == "" && crossed >= 0 {
			label = m.acoustic.displayLabel(crossed)
			m.snap.SpeakerAt = at
		}
		m.snap.LiveSpeakers = map[Source]string{SourceMic: "me", SourceSystem: label}
	}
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
	}
	m.snap.Segments = segments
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

func (m *Manager) speakerRunLocked() *voiceRun {
	m.snap.SpeakerFailed = false
	defer m.updateSpeakerProblemLocked()
	// Power-saving meetings name their speakers in the merged stream: one labeller per meeting.
	if !m.mode.Diarize() || m.ownSpeakers || m.cfg.SpeakerModel == nil || !m.cfg.Settings().LiveSpeakers {
		return nil
	}
	// A new process starts with unrelated slots. Never give it the existing
	// meeting's number-to-name map, even after switching labels off and on.
	if m.voice != nil && m.voice.ctx.Err() != nil || m.cfg.SpeakerReady != nil && !m.cfg.SpeakerReady() {
		m.snap.SpeakerFailed = true
		return nil
	}
	accepting := m.snap.State == StateStarting || m.snap.State == StateRecording
	if accepting && m.voice == nil {
		id := m.id
		m.voice = newVoiceRun(m.cfg.SpeakerModel, func(frames []speaker.Frame) {
			m.observeVoiceFrames(id, frames)
		}, func(msg string) {
			m.speakerStopped(id, msg)
		})
	}
	return m.voice
}

func (m *Manager) speakerStopped(id, msg string) {
	if m.cfg.Warn != nil {
		m.cfg.Warn(msg)
	}
	m.mu.Lock()
	if m.id != id || m.voice == nil || !m.mode.Diarize() {
		m.mu.Unlock()
		return
	}
	if tr := m.tracks[SourceSystem]; tr != nil && tr.voice.Swap(nil) == nil {
		m.mu.Unlock()
		return // The user switched labels off before the worker exited.
	}
	m.snap.SpeakerFailed = true
	m.snap.LiveSpeakers = nil
	m.snap.Segments = slices.Clone(m.snap.Segments)
	for i, seg := range m.snap.Segments {
		m.snap.Segments[i].Speaker = seg.confirmedSpeaker()
	}
	m.updateSpeakerProblemLocked()
	s := m.snap
	m.mu.Unlock()
	m.notify(s)
}

// RefreshLiveSpeakers applies a settings change without restarting capture.
func (m *Manager) RefreshLiveSpeakers() {
	m.mu.Lock()
	if m.timeline == nil || !m.mode.Diarize() || m.ownSpeakers || (m.state != StateRecording && m.state != StateStarting) {
		m.mu.Unlock()
		return
	}
	m.switchSpeakerModeLocked()
	s := m.snap
	m.mu.Unlock()
	m.notify(s)
}

// Keep the model's slot history while the system track is detached.
func (m *Manager) switchSpeakerModeLocked() {
	if tr := m.tracks[SourceSystem]; tr != nil && m.cfg.ASR != nil {
		tr.voice.Store(m.speakerRunLocked())
	}
	m.snap.LiveSpeakers = nil
	m.acoustic.pausedAt = max(m.acoustic.until, m.timeline.Elapsed())
	// The same classifier may deliver queued frames after a quick off/on.
	m.acoustic.acceptFrom = m.acoustic.pausedAt
}

// Keep the worker attached until it has saved the last confirmed labels.
func (m *Manager) finishVoiceLocked(ctx context.Context, limit time.Duration) {
	voice, id := m.voice, m.id
	if voice != nil && m.mode.Diarize() && m.cfg.Settings().LiveSpeakers {
		m.mu.Unlock()
		ctx, cancel := context.WithTimeout(ctx, limit)
		err := voice.drain(ctx)
		cancel()
		if err != nil {
			m.speakerStopped(id, "final speaker labels may be incomplete: "+err.Error())
		}
		m.mu.Lock()
	}
	if m.voice == voice {
		m.stopVoiceLocked()
	}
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

package meeting

import (
	"context"
	"fmt"
	"slices"
	"time"
)

// SetMode switches the meeting to mode without resetting the timeline:
// the tracks both modes record go on recording, those only the new mode
// has start, and those only the old one has stop. The new tracks start
// first, so a failure (system audio not allowed, say) leaves the meeting
// recording as it was.
func (m *Manager) SetMode(_ context.Context, id string, mode Mode) error {
	return m.setMode(id, mode, false)
}

// SetMeetingCaptions only switches between views with the same two tracks.
// A delayed bar request must never add a microphone or a system track.
func (m *Manager) SetMeetingCaptions(id string, show bool) error {
	mode := ModeMeeting
	if show {
		mode = ModeCaptions
	}
	return m.setMode(id, mode, true)
}

func (m *Manager) setMode(id string, mode Mode, captionsOnly bool) error {
	m.modeMu.Lock()
	defer m.modeMu.Unlock()
	m.mu.Lock()
	if err := m.requireID(id); err != nil {
		m.mu.Unlock()
		return err
	}
	if m.state != StateRecording && m.state != StatePaused {
		m.mu.Unlock()
		return fmt.Errorf("meeting: not active")
	}
	if captionsOnly && m.mode != ModeMeeting && m.mode != ModeCaptions {
		m.mu.Unlock()
		return fmt.Errorf("meeting: capture mode changed")
	}
	var chat TranslationChat
	if mode == ModeCaptions && !m.snap.Presenting {
		// Open the model before changing tracks so a failure leaves capture intact.
		runCtx := m.runCtx
		m.mu.Unlock()
		var err error
		chat, err = m.captionChat(runCtx)
		if err != nil {
			return err
		}
		m.mu.Lock()
		if m.id != id || (m.state != StateRecording && m.state != StatePaused) {
			m.mu.Unlock()
			return ErrNoMeeting
		}
	}
	old, next := m.mode.Sources(), mode.Sources()
	if m.state == StatePaused { // nothing records: Resume starts the new mode's tracks
		m.commitModeLocked(mode, chat)
		s := m.snap
		m.mu.Unlock()
		m.notify(s)
		return nil
	}
	runCtx := m.runCtx
	m.nextMode = mode
	m.mu.Unlock()
	added, dropped := sourcesToAdd(old, next), sourcesToAdd(next, old)
	for _, src := range added {
		if se := m.runTrack(runCtx, src, m.audioFor(src)); se != nil {
			m.mu.Lock()
			m.nextMode = ""
			m.dropTracksLocked(added)
			m.mu.Unlock()
			return se
		}
	}
	if m.modeStarted != nil {
		m.modeStarted()
	}
	m.mu.Lock()
	m.nextMode = ""
	if m.id == id && m.state == StatePaused {
		// Paused while the tracks started: Pause stopped them, and Resume
		// starts the new mode's, as when SetMode found it paused.
		m.dropTracksLocked(added) // lets go of mu while they stop
		if m.id == id && m.state == StatePaused {
			m.commitModeLocked(mode, chat)
			s := m.snap
			m.mu.Unlock()
			m.notify(s)
			return nil
		}
		m.mu.Unlock() // resumed meanwhile, in the old mode
		return fmt.Errorf("meeting: not active")
	}
	if m.id != id || m.state != StateRecording { // ended while the tracks started
		m.dropTracksLocked(added)
		m.mu.Unlock()
		return fmt.Errorf("meeting: not active")
	}
	changeSpeakers := m.mode.Diarize() != mode.Diarize()
	m.commitModeLocked(mode, chat)
	if changeSpeakers {
		m.switchSpeakerModeLocked()
	}
	m.dropTracksLocked(dropped)
	if mix := m.mix; mix != nil {
		// The merged stream goes on with the tracks the mode records.
		m.mu.Unlock()
		mix.setTracks(slices.Contains(next, SourceMic), slices.Contains(next, SourceSystem))
		m.mu.Lock()
	}
	s := m.snap
	m.mu.Unlock()
	m.notify(s)
	return nil
}

// dropTracksLocked stops the tracks of sources and forgets them and
// their losses: the mode does not have them, so nothing would stop or
// reopen them later, and a track that could not start must not count
// towards giving the source up (handleTrackLost). It lets go of mu while
// they stop.
func (m *Manager) dropTracksLocked(sources []Source) {
	m.stopTracksLocked(sources)
	if voice := m.voice; voice != nil && slices.Contains(sources, SourceSystem) {
		// A pause keeps the worker alive: queued frames can still arrive after the wait.
		m.mu.Unlock()
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		_ = voice.drain(ctx)
		cancel()
		m.mu.Lock()
	}
	for _, src := range sources {
		if tr := m.tracks[src]; tr != nil && tr.stopping { // not one reopened meanwhile
			delete(m.tracks, src)
		}
		delete(m.trackFails, src)
	}
}

// pauseTracksLocked drops the tracks for a pause and reports whether the
// meeting still records: it lets go of mu while they stop, and an End that
// comes meanwhile owns the meeting (Finish).
func (m *Manager) pauseTracksLocked(id string) bool {
	// Dropped, not only stopped: a track whose stop timed out must not write
	// its audio from before the pause into the period Resume starts.
	m.dropTracksLocked(m.openSourcesLocked())
	return m.id == id && m.state == StateRecording
}

// sourcesToAdd are the sources of new that old lacks.
func sourcesToAdd(old, new []Source) []Source {
	have := map[Source]bool{}
	for _, s := range old {
		have[s] = true
	}
	var add []Source
	for _, s := range new {
		if !have[s] {
			add = append(add, s)
		}
	}
	return add
}

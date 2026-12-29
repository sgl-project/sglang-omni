package meeting

import "time"

func (m *Manager) noteLevel(src Source, level float64) {
	m.mu.Lock()
	m.problems.noteLevel(src, level)
	if level > loudDBFS {
		m.diag.track(src).loud = m.cfg.Now()
	}
	m.mu.Unlock()
	m.refreshProblem(nil)
}

func (m *Manager) noteMicText() {
	m.mu.Lock()
	m.problems.noteMicText()
	m.mu.Unlock()
	m.refreshProblem(nil)
}

func (m *Manager) noteBacklog(d time.Duration) {
	m.mu.Lock()
	m.problems.noteBacklog(d)
	m.mu.Unlock()
	m.refreshProblem(nil)
}

func (m *Manager) noteFreeSpace(free int64) {
	m.mu.Lock()
	m.problems.noteFreeSpace(free)
	m.mu.Unlock()
	m.refreshProblem(nil)
}

func (m *Manager) refreshProblem(track *Problem) {
	m.mu.Lock()
	if track != nil {
		m.problems.setTrackProblem(track)
	}
	m.snap.Problem = m.problems.pick(m.mode, track)
	m.updateSpeakerProblemLocked()
	s := m.snap
	m.mu.Unlock()
	m.notify(s)
}

func (m *Manager) updateSpeakerProblemLocked() {
	if p := m.snap.Problem; p != nil && p.Key != ProblemKeySpeakerStopped {
		return // Never mask a recording problem with a missing label.
	}
	if m.snap.SpeakerFailed && m.mode.Diarize() {
		m.snap.Problem = &Problem{Key: ProblemKeySpeakerStopped}
	} else {
		m.snap.Problem = nil
	}
}

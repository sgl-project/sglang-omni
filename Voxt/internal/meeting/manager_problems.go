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
	if p := m.snap.Problem; p != nil && p.Key != ProblemKeySpeakerMissing && p.Key != ProblemKeySpeakerStopped {
		return // Never mask a recording problem with a missing label.
	}
	if m.snap.SpeakerFailed && m.mode.Diarize() {
		key := ProblemKeySpeakerStopped
		if m.cfg.SpeakerReady != nil && !m.cfg.SpeakerReady() {
			key = ProblemKeySpeakerMissing
		}
		m.snap.Problem = &Problem{Key: key}
	} else {
		m.snap.Problem = nil
	}
}

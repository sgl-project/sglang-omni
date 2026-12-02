package meeting

import "time"

func (m *Manager) noteLevel(src Source, level float64) {
	m.mu.Lock()
	m.problems.noteLevel(src, level)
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
	s := m.snap
	m.mu.Unlock()
	m.notify(s)
}

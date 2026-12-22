package harness

import "time"

// Close ends dsh's process with all it started, and returns when it is
// gone. The conversation is kept: a later Say starts dsh again and goes
// on with it, as New does with its ID.
func (s *Session) Close() { <-s.beginClose() }

// beginClose marks the session and queues cleanup under the same lock.
func (s *Session) beginClose() <-chan struct{} {
	// Signal cancellation before waiting behind a startup, approval or
	// command. Stop handles a live turn. A warm start has no turn yet.
	s.mu.Lock()
	defer s.mu.Unlock()
	s.closing++
	if s.snap.State.Busy() {
		s.stopLocked()
	} else if s.cancelStart != nil {
		s.cancelStart()
	}
	done := make(chan struct{})
	s.doLocked(func() {
		defer close(done)
		s.drop()
		if p := s.p; p != nil {
			s.p = nil
			p.close()
		}
		for _, old := range s.retired {
			_ = old.stopServices(nil, time.Now().Add(closeWait))
		}
		s.retired = nil
		if s.Snapshot().State.Busy() {
			s.rest(Stopped, "", nil)
		}
		s.mu.Lock()
		s.closing--
		s.mu.Unlock()
	})
	return done
}

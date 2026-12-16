package harness

import (
	"slices"
	"time"
)

type delivery struct {
	text string
	done func(bool)
}

func (d delivery) finish(ok bool) {
	if d.done != nil {
		d.done(ok)
	}
}

// Forward only accepts words for the active request. If queued, done
// runs on the session worker once dsh takes or rejects the words.
func (s *Session) Forward(text string, done func(bool)) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.snap.State != Working && s.snap.State != Asking {
		return false
	}
	// Keep rejected words out of the transcript. In particular they must
	// not postpone rest when the previous turn ends ahead of this job.
	delivered := func(ok bool) {
		if ok {
			s.passed++
			s.update(func(now *Snapshot) { now.Words = append(now.Words, text) })
		}
		done(ok)
	}
	s.doLocked(func() { s.tell(delivery{text, delivered}) })
	return true
}

// tell gives dsh the words the user says while it works.
func (s *Session) tell(d delivery) {
	if d.done == nil {
		s.passed++ // Say already recorded these words
	}
	now := s.Snapshot()
	if s.p == nil || !now.State.Busy() || now.State == Stopping {
		d.finish(false)
		return // it failed or was stopped a moment ago, and the user sees that
	}
	questions := slices.DeleteFunc(now.Asks, func(a Ask) bool { return a.Questions == nil })
	if len(questions) > 0 {
		// Forward carries speech sent before the bridge knew about the
		// question. Only ForwardAnswer can answer it by ID. Voxt uses Say.
		if d.done != nil {
			d.finish(false)
			return
		}
		d.text = saidToAsk(d.text)
	} else {
		d.text = said(d.text)
	}
	if !s.steer(d) {
		return
	}
	// The words are in: they are the answer.
	for _, a := range questions {
		_ = s.Answer(a.ID, nil)
	}
}

// Until the turn starts, the delivery is pending. Never turn a late
// bridge message into a new task if the previous turn has ended.
func (s *Session) steer(d delivery) bool {
	if s.prompted {
		s.held = append(s.held, d)
		return false
	}
	now := s.Snapshot()
	if s.p == nil || now.State == Stopping || !now.State.Busy() {
		d.finish(false)
		return false
	}
	got, err := s.p.plugin(3*time.Second, "steer", now.ID, d.text)
	ok := err == nil && got.OK
	if !ok && (d.done == nil || err == nil && got.Was == "idle" && now.Background > 0) {
		ok = s.prompt(d.text)
	}
	d.finish(ok)
	return ok
}

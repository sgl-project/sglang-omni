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

// Answer answers an ask with Questions: by question id, an option's
// label or the user's own words. nil sets the questions aside.
func (s *Session) Answer(ask string, answers map[string]string) error {
	return s.ForwardAnswer(ask, answers, nil)
}

// ForwardAnswer reports the result of writing the answer to the SDK.
func (s *Session) ForwardAnswer(ask string, answers map[string]string, done func(bool)) error {
	return s.settle(ask, done, func(a Ask) any {
		if answers == nil {
			return map[string]any{"cancelled": true}
		}
		var items []map[string]any
		for _, q := range a.Questions {
			item := map[string]any{"id": q.ID, "selected": []string{}}
			answer := answers[q.ID]
			if slices.ContainsFunc(q.Options, func(o Option) bool { return o.Label == answer }) {
				item["selected"] = []string{answer}
			} else if answer != "" {
				item["custom"] = answer
			}
			items = append(items, item)
		}
		return map[string]any{"answers": items}
	})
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

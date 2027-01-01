package harness

import (
	"context"
	"errors"
	"slices"
	"time"
)

// tell gives dsh the words the user says while it works.
func (s *Session) tell(said request) {
	s.passed++ // Say already recorded these words
	now := s.Snapshot()
	if s.p == nil || !now.State.Busy() || now.State == Stopping {
		return // it failed or was stopped a moment ago, and the user sees that
	}
	if !s.more(said) {
		s.giveUp()
		s.fail(&turnError{ReasonFollowUp, "could not confirm follow-up delivery"})
		return
	}
	text := said.text()
	questions := slices.DeleteFunc(now.Asks, func(a Ask) bool { return a.Questions == nil })
	if len(questions) > 0 {
		text = saidToAsk(text)
	} else {
		text = during(text)
	}
	if !s.steer(text) {
		return
	}
	// The words are in: they are the answer.
	for _, a := range questions {
		_ = s.Answer(a.ID, nil)
	}
}

// more tells the plugin what the user says or attaches during a turn. It has
// to know before the model does: from then on a step can act on it.
func (s *Session) more(said request) bool {
	if s.p == nil {
		return false
	}
	got, err := s.p.send(2*time.Second, map[string]string{"method": "more", "words": said.words, "selection": said.selection})
	if err != nil || !got.OK {
		return false
	}
	s.trust.More(said.words)
	return true
}

// Hold follow-up words until the requested turn starts.
func (s *Session) steer(text string) bool {
	if s.prompted {
		s.held = append(s.held, text)
		return false
	}
	now := s.Snapshot()
	if s.p == nil || now.State == Stopping || !now.State.Busy() {
		return false
	}
	got, err := s.p.plugin(3*time.Second, "steer", now.ID, text)
	if err == nil && got.OK {
		return true
	}
	// Only an explicit idle reply proves the words were not queued.
	if err == nil && got.Was == "idle" && got.Error == "" {
		return s.prompt(text)
	}
	s.giveUp()
	s.fail(&turnError{ReasonFollowUp, "could not confirm follow-up delivery"})
	return false
}

// prompt gives dsh a turn to do.
func (s *Session) prompt(text string) bool {
	if s.Snapshot().State == Stopping {
		return false
	}
	ctx, cancel := context.WithTimeoutCause(context.Background(), s.startWait, errors.New("DeepSeek Harness took no request"))
	defer cancel()
	s.prompted = true
	err := s.p.call(ctx, "session/prompt", map[string]any{
		"sessionId": s.p.id, "contentBlocks": []any{map[string]string{"type": "text", "text": text}},
	})
	id := s.p.id
	if err == nil {
		s.update(func(now *Snapshot) { now.ID = id }) // dsh has it now, and can resume it
	} else {
		if said := (*rpcError)(nil); !errors.As(err, &said) {
			s.update(func(now *Snapshot) {
				if now.ID == "" {
					now.Agents = append(now.Agents, id) // dsh may have stored the words: they go when the task is deleted
				}
			})
			s.giveUp() // it could still take the request, and work unseen
		}
		if s.Snapshot().State != Stopping {
			s.prompted = false
		}
		s.fail(err)
	}
	return err == nil
}

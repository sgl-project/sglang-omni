package harness

import (
	"slices"
	"time"
)

// tell gives dsh the words the user says while it works.
func (s *Session) tell(text string) {
	s.passed++ // Say already recorded these words
	now := s.Snapshot()
	if s.p == nil || !now.State.Busy() || now.State == Stopping {
		return // it failed or was stopped a moment ago, and the user sees that
	}
	questions := slices.DeleteFunc(now.Asks, func(a Ask) bool { return a.Questions == nil })
	if len(questions) > 0 {
		text = saidToAsk(text)
	} else {
		text = said(text)
	}
	if !s.steer(text) {
		return
	}
	// The words are in: they are the answer.
	for _, a := range questions {
		_ = s.Answer(a.ID, nil)
	}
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
	// Only an explicit idle refusal proves the words were not queued.
	// A lost reply after agent.steer must never replay a user action.
	if err == nil && got.Was == "idle" && got.Error == "" {
		return s.prompt(text)
	}
	s.giveUp()
	s.fail(&turnError{ReasonFollowUp, "could not confirm follow-up delivery"})
	return false
}

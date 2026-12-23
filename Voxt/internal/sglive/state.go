package sglive

import "fmt"

// Event is one message of the gateway. Each type sets only some fields.
type Event struct {
	Type    string         `json:"type"`
	Text    string         `json:"text"`    // user_text, task, ignored
	Partial bool           `json:"partial"` // user_text: the user may still be speaking
	Route   string         `json:"route"`   // task: look, or the name of a single action
	Action  map[string]any `json:"action"`  // action, confirm_request, declined
	ID      int            `json:"id"`      // confirm_request
	Answer  string         `json:"answer"`  // done
	Message string         `json:"message"` // error
	Reason  string         `json:"reason"`  // stopped
	On      bool           `json:"on"`      // dictation
	Typing  bool           `json:"typing"`  // dictation: the request also has text to type
	Status  string         `json:"status"`  // action: succeeded, failed or uncertain
	// Terminal, of ignored and error: no task runs on. Without it, the task
	// that ran before does.
	Terminal bool `json:"terminal"`
}

// ActionText describes the event's action for a person: what it does, and to
// which control.
func (e Event) ActionText() string {
	text := fmt.Sprint(e.Action["action"])
	for _, key := range []string{"target", "element", "text", "key", "name", "option", "url"} {
		if value, ok := e.Action[key]; ok && value != "" {
			return text + " " + fmt.Sprint(value)
		}
	}
	return text
}

// Phase is where the request sent last stands.
type Phase uint8

const (
	Idle       Phase = iota // no request, or it ended
	Routing                 // sent; the gateway has not said what it will do
	Running                 // the gateway acts
	Confirming              // the gateway waits for Confirm
)

// task is where one task stands. A task that does not run is Idle.
type task struct {
	phase       Phase
	confirmID   int
	confirmText string
	end         *Event // what ended it while the request after it was Routing
}

// State is the client's view of the gateway. The gateway does not send it: the
// client derives it from the events.
type State struct {
	Request     int // counts the requests sent on this connection
	Phase       Phase
	ConfirmID   int    // of the open confirmation
	ConfirmText string // what it asks about
	Dictating   bool   // the gateway types what it is sent
	// Before is what ended the task before the last request, when that request
	// then did not start. Its answer or error is the newest result.
	Before *Event

	// earlier is the task that runs on while the last request is Routing. It
	// ends when the request starts, and goes on when the request does not.
	earlier task
	stops   int // sent and not acknowledged
	stale   int // of stops, those sent before the last request
}

func (s *State) enter(t task) {
	s.Phase, s.ConfirmID, s.ConfirmText, s.Before, s.earlier = t.phase, t.confirmID, t.confirmText, t.end, task{}
}

func (s *State) sent() {
	earlier := s.earlier
	if s.Phase != Routing {
		earlier = task{phase: s.Phase, confirmID: s.ConfirmID, confirmText: s.ConfirmText}
	}
	s.enter(task{phase: Routing})
	s.earlier = earlier
	s.Request++
	s.stale = s.stops
}

// Apply moves the state on by one event and reports whether the event ended
// the request sent last. Events do not say which request they belong to. While
// a request is Routing, an action, a confirm_request, a done or a declined
// event can only come from the earlier task, because its own come after its
// task event. Dictated text is the exception: it has no task event.
func (s *State) Apply(e Event) (ended bool) {
	before := s.Phase
	own := before != Routing || s.Dictating
	switch e.Type {
	case "task":
		s.enter(task{phase: Running})
	case "confirm_request":
		if asking := (task{phase: Confirming, confirmID: e.ID, confirmText: e.ActionText()}); own {
			s.enter(asking)
		} else {
			s.earlier = asking
		}
	case "done", "declined":
		if own {
			s.enter(task{})
		} else {
			s.earlier = task{end: &e}
		}
	case "stopped":
		stale := false
		if e.Reason == "button" && s.stops > 0 {
			s.stops--
			if stale = s.stale > 0; stale {
				s.stale--
			}
		}
		if e.Reason == "superseded" || stale {
			s.earlier = task{}
		} else {
			s.enter(task{})
		}
	case "dictation":
		s.Dictating = e.On
		switch {
		case e.Typing:
			s.enter(task{phase: Running})
		case before == Routing && s.stops == 0:
			s.enter(task{})
		} // otherwise a stop turned it off, and its stopped event ends the request
	case "ignored", "error":
		switch {
		case before != Routing && !e.Terminal: // not about the running task
		case before == Routing && e.Terminal && s.earlier.phase != Idle:
			s.earlier = task{end: &e} // it is the earlier task that ended
		default:
			s.enter(s.earlier)
		}
	}
	return before != Idle && s.Phase == Idle
}

package sglive

import "fmt"

// Event is one message of the gateway. Each type sets only some fields.
type Event struct {
	Type    string         `json:"type"`
	Text    string         `json:"text"`    // user_text, task, ignored
	Partial bool           `json:"partial"` // user_text: the user may still be speaking
	Route   string         `json:"route"`   // task
	Action  map[string]any `json:"action"`  // action, confirm_request, declined
	ID      int            `json:"id"`      // confirm_request
	Answer  string         `json:"answer"`  // done
	Message string         `json:"message"` // error
	Reason  string         `json:"reason"`  // stopped
	On      bool           `json:"on"`      // dictation
	Failed  bool           `json:"failed"`  // action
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

// lookRoute is the route of a task that works from the screen step by step.
// Any other route is one action.
const lookRoute = "look"

// State is the client's view of the gateway. The gateway does not send it: the
// client derives it from the events.
type State struct {
	Request   int // counts the requests sent on this connection
	Phase     Phase
	Route     string // of the running task
	ConfirmID int    // of the open confirmation
	Dictating bool   // the gateway types what it is sent

	stops int // sent and not acknowledged
	stale int // of stops, those sent before the last request
}

func (s *State) enter(phase Phase) { s.Phase, s.Route, s.ConfirmID = phase, "", 0 }

func (s *State) sent() {
	s.enter(Routing)
	s.Request++
	s.stale = s.stops
}

// Apply moves the state on by one event and reports whether the event ended
// the request sent last. Events do not say which request they belong to. While
// a request is Routing, an action, a done or a declined event can only come
// from the task it replaces, because its own come after its task event.
// Dictated text is the exception: it has no task event.
func (s *State) Apply(e Event) (ended bool) {
	before := s.Phase
	own := before != Routing || s.Dictating
	switch e.Type {
	case "task":
		s.enter(Running)
		s.Route = e.Route
	case "confirm_request":
		if own {
			s.Phase, s.ConfirmID = Confirming, e.ID
		}
	case "action":
		if own && s.Route != lookRoute {
			s.enter(Idle) // a routed action has no done event
		}
	case "done", "declined":
		if own {
			s.enter(Idle)
		}
	case "stopped":
		stale := false
		if e.Reason == "button" && s.stops > 0 {
			s.stops--
			if stale = s.stale > 0; stale {
				s.stale--
			}
		}
		if e.Reason != "superseded" && !stale {
			s.enter(Idle)
		}
	case "dictation":
		s.Dictating = e.On
		s.enter(Idle)
	case "ignored", "error":
		s.enter(Idle)
	}
	return before != Idle && s.Phase == Idle
}

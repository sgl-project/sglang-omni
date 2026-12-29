package sglive

import (
	"fmt"
	"slices"
)

// Event is one message of the gateway. Each type sets only some fields.
type Event struct {
	Type     string         `json:"type"`
	Request  string         `json:"request"`   // the id of the text it belongs to
	Kind     string         `json:"kind"`      // assistant_message: question or progress
	Text     string         `json:"text"`      // user_text, task, ignored, assistant_message
	Partial  bool           `json:"partial"`   // user_text: the user may still be speaking
	Route    string         `json:"route"`     // task: look, or the name of a single action
	Action   map[string]any `json:"action"`    // action, confirm_request, declined
	ActionID int            `json:"action_id"` // action, action_feedback: counts the actions of a request
	ID       int            `json:"id"`        // confirm_request, assistant_message, question_answered and screen_upload
	Answer   string         `json:"answer"`    // done
	Message  string         `json:"message"`   // error
	Code     string         `json:"code"`      // error: model, screen or internal
	Reason   string         `json:"reason"`    // stopped
	On       bool           `json:"on"`        // dictation
	Typing   bool           `json:"typing"`    // dictation: the request also has text to type
	Status   string         `json:"status"`    // action: succeeded, failed or uncertain; action_feedback: no_effect and others
	State    string         `json:"state"`     // screen_upload: start or end
	Loading  []string       `json:"loading"`   // models_ready: the local models that warm-up asked and that have not answered

	Screen    string `json:"screen"`    // ready: client, desktop or browser, whose screen it is
	CallID    string `json:"call_id"`   // call
	Name      string `json:"name"`      // call: act or look
	Arguments Act    `json:"arguments"` // call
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

// Ask is what the gateway waits for: a yes or no before an action, or the
// answer to a question. Its ID is 0 when nothing is open.
type Ask struct {
	Request  string
	ID       int
	Question bool
	Text     string
}

// Confirms reports whether an action waits for a yes or no. A text sent now
// declines it.
func (a Ask) Confirms() bool { return a.ID != 0 && !a.Question }

type request struct {
	id      string
	started bool   // the gateway acts on it; before, it is still being routed
	looks   bool   // this request was routed to the model that sees the screen
	ended   bool   // no event of it follows
	outcome *Event // what it came to; nil: it was stopped or replaced
}

// Turn is where a request stands, together with those sent while it ran: a new
// request replaces the running one, or leaves it alone if it does not start.
type Turn struct {
	Ask      Ask
	requests []request // the oldest first
	answers  []string  // the ids of answers that began no request so far
}

// Sent adds a request, before it goes to the gateway.
func (t *Turn) Sent(id string) { t.requests = append(t.requests, request{id: id}) }

// Answered keeps the id of an answer, before it goes to the gateway. Only an
// answer that replaces the task becomes a request, with its first event.
func (t *Turn) Answered(id string) { t.answers = append(t.answers, id) }

// Begins reports whether e is the first event of an answer that became a request.
func (t *Turn) Begins(e Event) bool {
	return slices.Contains(t.answers, e.Request) && t.index(e.Request) < 0
}

// Live reports whether the turn has request id, and more of it can follow.
func (t *Turn) Live(id string) bool {
	return slices.ContainsFunc(t.requests, func(r request) bool { return r.id == id && !r.ended })
}

// Over reports whether every request has ended.
func (t *Turn) Over() bool {
	return !slices.ContainsFunc(t.requests, func(r request) bool { return !r.ended })
}

// Routed reports whether the gateway has said what it does with the newest
// request.
func (t *Turn) Routed() bool {
	n := len(t.requests)
	return n == 0 || t.requests[n-1].started || t.requests[n-1].outcome != nil
}

// Looking reports whether the newest request that started still needs the
// screen model. An ignored follow-up leaves that request in place. A dictation
// replaces it without sending a task event of its own.
func (t *Turn) Looking() bool {
	for _, r := range slices.Backward(t.requests) {
		if r.started {
			return r.looks && !r.ended && r.outcome == nil
		}
	}
	return false
}

// Outcome is what the newest request that started came to. If none did, it is
// that of the newest. nil: it was stopped.
func (t *Turn) Outcome() *Event {
	var outcome *Event
	for _, r := range t.requests {
		if r.started || !t.started() {
			outcome = r.outcome
		}
	}
	return outcome
}

func (t *Turn) started() bool {
	return slices.ContainsFunc(t.requests, func(r request) bool { return r.started })
}

// Resumes are the requests whose words are still to be done, for a turn that
// broke off: the newest that started, then the follow-ups that answered its
// question or were not decided. Those that the gateway ignored are not. If the
// newest is over, only the undecided ones are left, if there are any.
func (t *Turn) Resumes() []string {
	started, first := t.started(), 0
	for i, r := range t.requests {
		if r.started || !started && (r.outcome == nil || r.outcome.Type != "ignored") {
			first = i
		}
	}
	var ids []string
	for i, r := range t.requests {
		follows := i > first && started && (r.outcome == nil || r.outcome.Type == "question_answered")
		if i == first || follows {
			ids = append(ids, r.id)
		}
	}
	if len(ids) == 0 {
		return nil
	}
	if end := t.requests[first].outcome; end != nil && (end.Type == "done" || end.Type == "declined") {
		waits := slices.DeleteFunc(slices.Clone(ids), func(id string) bool { return t.requests[t.index(id)].outcome != nil })
		if len(waits) > 0 {
			return waits
		}
	}
	return ids
}

// Done is the end of a turn with nothing left to do, also before the gateway
// says that its requests ended. nil: something is.
func (t *Turn) Done() *Event {
	for _, r := range slices.Backward(t.requests) {
		if r.outcome == nil || r.started && r.outcome.Type != "done" {
			return nil
		}
		if r.started {
			return r.outcome
		}
	}
	return nil
}

// Refuses reports whether e says that a follow-up does not start.
func (t *Turn) Refuses(e Event) bool {
	i := t.index(e.Request)
	return i >= 0 && !t.requests[i].started && t.started() && (e.Type == "ignored" || e.Type == "error")
}

func (t *Turn) index(id string) int {
	return slices.IndexFunc(t.requests, func(r request) bool { return r.id == id })
}

// Apply moves the turn on by one event and reports whether the event belongs to
// it. Only ended ends a request; the events before it say what it came to.
func (t *Turn) Apply(e Event) bool {
	answered := e.Type == "question_answered" && t.Ask.Question && t.Ask.ID == e.ID
	if answered {
		t.Ask = Ask{}
	}
	if t.Begins(e) {
		t.requests = append(t.requests, request{id: e.Request, started: true}) // the old task is over
	}
	i := t.index(e.Request)
	if i < 0 {
		return answered
	}
	r := &t.requests[i]
	switch e.Type {
	case "task":
		r.started = true
		r.looks = e.Route == "look"
	case "confirm_request":
		t.Ask = Ask{Request: e.Request, ID: e.ID, Text: e.ActionText()}
	case "assistant_message":
		if e.Kind == "question" {
			t.Ask = Ask{Request: e.Request, ID: e.ID, Question: true, Text: e.Text}
		}
	case "action":
		r.started = true // dictated text has no task event
		r.looks = false // this request has already received the first model action
		if t.Ask.Request == e.Request {
			t.Ask = Ask{} // it was answered on the gateway's own bar
		}
	case "dictation":
		r.started = true
		if !e.Typing {
			r.outcome = &e
		}
	case "done", "declined":
		r.started, r.outcome = true, &e
	case "ignored", "error", "question_answered":
		r.outcome = &e
	case "ended":
		r.ended = true
		if t.Ask.Request == e.Request {
			t.Ask = Ask{}
		}
	}
	return true
}

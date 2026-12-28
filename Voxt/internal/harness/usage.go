package harness

import (
	"crypto/sha256"
	"encoding/json"
	"slices"
	"strings"
)

// Reported tokens are accounting only. Bound turns with missing usage.
const maxUnmeteredResponses = 25

// maxRefusals is how many different steps the user refuses before the turn ends.
const maxRefusals = 3

type turnUsage struct {
	reads     map[string][]observation
	unmetered int
	refusals  int     // different steps the user refused
	opened    string  // the page (pageOf) whose open the user allowed last: its card covers the read in the same call
	signIn    *signIn // to be saved when its step ends
}

func (u *turnUsage) exhausted() bool {
	return u.unmetered >= maxUnmeteredResponses
}

func (s *Session) limitLocked(now *Snapshot) {
	if now.State == Working || now.State == Asking {
		now.Reason = ReasonBudget
		s.stopLocked()
	}
}

// Do not count cached input twice. The runtime's reported total includes it.
// If an endpoint sends no usage, count responses as a fallback.
func (s *Session) recordUsageLocked(now *Snapshot, sessionID string, tokens int) {
	if tokens > 0 {
		now.Tokens += tokens
		now.TurnTokens += tokens
		if sessionID != "" && sessionID != now.ID {
			now.TurnAgentTokens += tokens
		}
	} else {
		s.unmetered++
	}
}

// Equal text and equal usage are both common across distinct model calls.
// An event without an explicit identity cannot be safely deduplicated.
func (s *Session) replayed(e event) bool {
	if e.SessionID == "" {
		return false
	}
	var id string
	if json.Unmarshal(e.Event.Data.Message.ID, &id) != nil || strings.TrimSpace(id) == "" {
		if json.Unmarshal(e.Event.EventID, &id) != nil || strings.TrimSpace(id) == "" {
			return false
		}
		id = "event:" + id
	} else {
		id = "message:" + id
	}
	key := [2]string{e.SessionID, id}
	if s.seenMessages[key] {
		return true
	}
	if s.seenMessages == nil {
		s.seenMessages = make(map[[2]string]bool)
	}
	s.seenMessages[key] = true
	return false
}

type observation struct {
	input, result [sha256.Size]byte
	read, failed  bool
}

// Ignore changing descriptions. Only a read or an explicit failure provides
// evidence of no progress. A successful click by itself proves neither.
func (s *Session) repeatedRead(step Step, text string) bool {
	if step.Denied && s.refusals > 0 {
		return false // stopRefused counts these
	}
	// An inspector guessing parameters produces a different error each
	// time. Count failed attempts together until a tool makes progress.
	if step.Tool == "cordis_inspect" && step.Failed {
		return s.observe(step.sessionID, observation{failed: true}, false)
	}
	var args struct {
		Action, URL, App      string
		Element, Label, Value json.RawMessage
	}
	if (step.Tool != "voxt_browser" && step.Tool != "voxt_computer") ||
		json.Unmarshal([]byte(step.Input), &args) != nil || args.Action == "" ||
		(step.Tool == "voxt_browser" && args.URL == "") || (step.Tool == "voxt_computer" && args.App == "") || text == "" {
		// Keep recent browser reads across unrelated tool calls. A different
		// tool still ends a series of failed inspector calls.
		if history := s.reads[step.sessionID]; len(history) > 0 && history[len(history)-1].input == ([sha256.Size]byte{}) {
			delete(s.reads, step.sessionID)
		}
		return false
	}
	fields := []string{step.Tool, args.Action}
	if args.Action == "read" {
		// Compare the page path and the actual result. Query parameters,
		// fragments and unused control fields may change on identical reads.
		// The result hash still distinguishes different views of a web app.
		if step.Tool == "voxt_browser" {
			address, _, _ := strings.Cut(args.URL, "#")
			address, _, _ = strings.Cut(address, "?")
			fields = append(fields, address)
		} else {
			fields = append(fields, args.App)
		}
	} else {
		fields = append(fields, args.URL, args.App, string(args.Element), string(args.Label), string(args.Value))
	}
	input, _ := json.Marshal(fields) // strings only
	current := observation{input: sha256.Sum256(input), result: sha256.Sum256([]byte(text)), read: args.Action == "read", failed: step.Failed}
	unchanged := step.Tool == "voxt_browser" && current.read && !current.failed && text == "Page unchanged. Use the previous snapshot or stop."
	return s.observe(step.sessionID, current, unchanged)
}

func (s *Session) observe(sessionID string, current observation, unchanged bool) bool {
	if s.reads == nil {
		s.reads = make(map[string][]observation)
	}
	history := s.reads[sessionID]
	// The browser can omit the body for consecutive identical snapshots.
	// Treat that response as identical to the immediately preceding read.
	if unchanged && len(history) > 0 {
		prev := history[len(history)-1]
		if prev.input == current.input && !prev.failed {
			current.result = prev.result
		}
	}
	const maxPeriod = 8
	if len(history) == 3*maxPeriod {
		history = history[1:]
	}
	history = append(history, current)
	s.reads[sessionID] = history
	n := len(history)
	for period := 1; period <= maxPeriod && n >= 3*period; period++ {
		cycle := history[n-period:]
		if !slices.Equal(history[n-3*period:n-period], history[n-2*period:]) {
			continue
		}
		if slices.ContainsFunc(cycle, func(o observation) bool { return o.read }) ||
			!slices.ContainsFunc(cycle, func(o observation) bool { return !o.failed }) {
			return true
		}
	}
	return false
}

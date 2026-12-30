package harness

import (
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/chromebridge"
)

const (
	// chromePrefix starts the account of the user's own Chrome. What follows
	// names the Chrome, and not who is signed in there.
	chromePrefix = "chrome:"
	whyNoChrome  = "Voxt could not pass this permission on to the user's Chrome. Do not use another browser instead. Tell the user to choose Connect in the Voxt extension in their Chrome and to try again."
)

// ownChrome is what this turn may do in the user's own Chrome. The extension
// holds nothing but the grant of one step, so Decide stays the only place
// that remembers an answer.
type ownChrome struct {
	session string // names the turn's pages, "" while the task does not use that Chrome
	step    string // the call that has a grant
}

func callOf(step Step) string { return step.sessionID + "\x00" + step.ID }

// routeGrant passes an answer on to the user's own Chrome.
func (s *Session) routeGrant(a Ask) error {
	account, ok := strings.CutPrefix(a.Account, chromePrefix)
	if !ok {
		return nil
	}
	if err := chromebridge.Grant(s.chrome.session, a.Origin, account); err != nil {
		return err
	}
	s.chrome.step = callOf(a.Step)
	return nil
}

// endGrant ends it with the step it was for.
func (s *Session) endGrant(step Step) {
	if s.chrome.step == "" || s.chrome.step != callOf(step) {
		return
	}
	s.chrome.step = ""
	_ = chromebridge.End(s.chrome.session) // without Chrome there is nothing to end, and a grant ends by itself
}

// leaveChrome ends all that this turn does there, also what runs now.
func (s *Session) leaveChrome() {
	if s.chrome.session != "" {
		_ = chromebridge.Revoke(s.chrome.session) // the same
	}
}

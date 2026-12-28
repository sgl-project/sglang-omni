package harness

import (
	"slices"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/trust"
)

// The sentences the model gets for a step that does not run.
const (
	whyDeclined = "The user declined this step. Do not repeat it or reach it another way. Continue without it, or say what is missing."
	whyAway     = "The user declined this site or app for now, not only this step. Do not use it again or reach it another way. Continue without it, or say what is missing."
	whyUnclear  = "Voxt could not check this step, so it did not run. Read the page again, or tell the user."
)

func whyNot(v trust.Verdict) string {
	switch v.Why {
	case trust.Unverified:
		return whyUnclear
	case trust.Away:
		return whyAway
	}
	return whyDeclined
}

// present decides a step before anybody sees a card.
func (s *Session) present(ask Ask, open asked) {
	if ask.Facts.Step == "" {
		s.ask(ask, open)
		return
	}
	state := s.Snapshot().State
	if state != Working && state != Asking {
		return
	}
	if ask.Account != "" && ask.Op != "sign_in" {
		s.update(func(now *Snapshot) {
			if i := slices.Index(now.Steps, ask.Step); i >= 0 {
				ask.Step.Account = ask.host()
				now.Steps[i] = ask.Step
			}
		})
	}
	ask.Verdict = s.trust.Decide(ask.Facts)
	if ask.Op == "read" && ask.Verdict.Do != trust.Refuse && s.opened == pageOf(ask) {
		ask.Verdict.Do = trust.Allow // the card of this open said so
	}
	switch ask.Verdict.Do {
	case trust.Allow:
		if s.routeGrant(ask) != nil {
			s.refuse(ask.Step, whyNoChrome, open)
			return
		}
		open.p.reply(open.rpc, allowed(true))
	case trust.Refuse:
		s.refuse(ask.Step, whyNot(ask.Verdict), open)
	default:
		s.ask(ask, open)
	}
}

// pageOf names the call and the site of a step on a page.
func pageOf(a Ask) string {
	return strings.Join([]string{a.Step.sessionID, a.Step.ID, a.Facts.Place.Key, a.Facts.Place.Account}, "\x00")
}

// refuse tells the plugin why before the runtime learns that the step does
// not run: the runtime passes on no reason.
func (s *Session) refuse(step Step, why string, open asked) {
	// If the words are lost, the plugin has a sentence of its own.
	_, _ = open.p.send(time.Second, map[string]string{"method": "why", "agent": step.sessionID, "call": step.ID, "text": why})
	open.p.reply(open.rpc, allowed(false))
}

// Allow gives or refuses the permission an ask wants, for that one step.
func (s *Session) Allow(ask string, yes bool) error { return s.permit(ask, yes, false) }

// AllowMore allows a step and, if that was offered, others: at the same site
// for the rest of the task, or in the same app until the turn ends. For a
// sign-in it also keeps that on this Mac.
func (s *Session) AllowMore(ask string) error { return s.permit(ask, true, true) }

func (s *Session) permit(id string, yes, more bool) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	i := slices.IndexFunc(s.snap.Asks, func(a Ask) bool { return a.ID == id })
	if i < 0 || s.snap.State == Stopping || s.snap.Asks[i].Questions != nil {
		return ErrNoAsk
	}
	a := s.snap.Asks[i]
	if !yes {
		// Match the actual pending call. Helpers can reuse a call ID.
		if j := slices.Index(s.snap.Steps, a.Step); j >= 0 {
			s.snap.Steps[j].Denied = true
		}
	}
	s.dropLocked(i)
	grant := s.trust.Granting()
	s.doLocked(func() { s.answered(a, yes, more, grant) })
	return nil
}

// answered carries out the user's answer. What was offered may have changed
// since the card was drawn, so it is decided again.
func (s *Session) answered(a Ask, yes, more bool, grant func(trust.Place)) {
	open, ok := s.asks[a.ID]
	if !ok || s.Snapshot().State == Stopping {
		return
	}
	decided, why := a.Facts.Step != "", ""
	keep := more && a.offersToKeep()
	switch {
	case !yes && decided:
		why = whyDeclined
		s.refusals = s.trust.Refuse(a.Facts, a.Verdict.Offer)
		if a.Verdict.Offer {
			why = whyAway
			defer s.reconsider() // other cards about the same place
		}
		defer s.stopRefused()
	case yes && decided:
		v := s.trust.Decide(a.Facts)
		more = more && v.Offer
		if v.Do == trust.Refuse {
			yes, why = false, whyNot(v)
		}
	}
	if yes && keep && !s.remember(a.Step) {
		yes, why = false, whyUnclear
	}
	if yes && s.cfg.Approve {
		if err := s.backupApproved(a.Step); err != nil {
			s.backupErr = &turnError{ReasonVersion, err.Error()}
			yes, why = false, whyUnclear
		}
		if s.Snapshot().State == Stopping {
			return
		}
	}
	if yes && decided && s.routeGrant(a) != nil {
		yes, why = false, whyNoChrome
	}
	if !yes && decided {
		delete(s.asks, a.ID)
		s.refuse(a.Step, why, open)
		return
	}
	if s.reply(a.ID, allowed(yes)) && yes && decided {
		if a.Op == "open" {
			s.opened = pageOf(a)
		}
		if keep {
			s.signIn = &signIn{step: a.Step, site: SavedSite{Name: a.host(), ID: strings.TrimPrefix(a.Account, notKept), Hosts: []string{a.host()}}}
		}
		if more {
			grant(a.Facts.Place)
			s.keepHost(a)
			s.reconsider()
		}
	}
}

// stopRefused ends the turn at the third step the user refuses: the task does
// not know what they want.
func (s *Session) stopRefused() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.refusals >= maxRefusals && (s.snap.State == Working || s.snap.State == Asking) && len(s.snap.Words) == s.passed {
		s.snap.Reason = ReasonRefused
		s.stopLocked()
	}
}

// reconsider decides the open asks again after the user allowed or refused a
// whole place.
func (s *Session) reconsider() {
	for _, a := range s.Snapshot().Asks {
		open, ok := s.asks[a.ID]
		if !ok || a.Facts.Step == "" {
			continue
		}
		v := s.trust.Decide(a.Facts)
		if v.Do != trust.Ask {
			s.withdrawPermission(a.ID)
			s.present(a, open)
			continue
		}
		s.update(func(now *Snapshot) {
			if i := slices.IndexFunc(now.Asks, func(b Ask) bool { return b.ID == a.ID }); i >= 0 {
				now.Asks = slices.Clone(now.Asks)
				now.Asks[i].Verdict = v
			}
		})
	}
}

// Holds reports whether the task may do something without a card that Revoke
// would take back.
func (s *Session) Holds() bool { return s.trust.Holds() }

// Revoke takes back what the user allowed in this task. What runs goes on.
func (s *Session) Revoke() { s.trust.Revoke() }

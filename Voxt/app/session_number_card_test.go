package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestNoSessionNumberWithoutCard: with several sessions, only a run of a
// feature that opens a card shows the session number on the pill and
// titles the session (wall 147, wall 159). Transcribe and Translate with
// their card off just type, so they belong to no session.
func TestNoSessionNumberWithoutCard(t *testing.T) {
	for _, c := range []struct {
		kind store.Kind
		card bool
		want int
	}{
		{store.KindTranscribe, false, 0},
		{store.KindTranslate, false, 0},
		{store.KindTranscribe, true, 2},
		{store.KindTranslate, true, 2},
		{store.KindRewrite, false, 2},
	} {
		a := &app{slots: []parkedSlot{{id: 0, title: "earlier"}, {id: 1}}, slot: 1}
		a.prefs.Features.SessionsOn = true
		a.prefs.Features.Transcribe.ShowCard, a.prefs.Features.Translate.ShowCard = c.card, c.card
		a.sess = session.Snapshot{Kind: c.kind, State: session.Recording}
		if got := a.sessionNumber(); got != c.want {
			t.Errorf("%s card=%t: session number %d, want %d", c.kind, c.card, got, c.want)
		}
		if c.want != 0 {
			continue
		}
		a.titleSession(session.Snapshot{ID: "run", Kind: c.kind, State: session.Done, Raw: "what I said"})
		if title := a.slots[1].title; title != "" {
			t.Errorf("%s without its card titled the session %q", c.kind, title)
		}
	}
}

// TestCardlessTranslateCardStaysOutOfTheSession: Translate with its card
// off still answers on a card when the target cannot take typing (text on
// a web page), so the translation can be read. That card is outside the
// sessions (wall 177): it neither titles the session nor is saved as its
// card; the session's own card, set under it, is.
func TestCardlessTranslateCardStaysOutOfTheSession(t *testing.T) {
	a := &app{slots: []parkedSlot{{id: 0, title: "earlier"}, {id: 1}}, slot: 1}
	a.prefs.Features.SessionsOn = true
	a.titleSession(session.Snapshot{ID: "run", Kind: store.KindTranslate, State: session.Done, Card: true, Selection: "Good morning"})
	if title := a.slots[1].title; title != "" {
		t.Errorf("a Translate card with the card off titled the session %q", title)
	}
}

// TestCardlessTranslateCardShowsNoSessionRow: the session row marks the
// card's session; a Translate card shown with its card off is in none, so
// it has no row, while a Rewrite card keeps its row.
func TestCardlessTranslateCardShowsNoSessionRow(t *testing.T) {
	a := &app{slots: []parkedSlot{{id: 0, title: "earlier"}, {id: 1, title: "now"}}, slot: 1}
	a.prefs.Features.SessionsOn = true
	a.openAnswer(session.Snapshot{ID: "tr", Kind: store.KindTranslate, Result: "早上好", State: session.Done, Card: true})
	a.prefs.Features.Translate.ShowCard = true
	if got := a.sessionCardProjectionInput().Sessions; len(got) != 0 {
		t.Errorf("the Translate card shows the session row %+v", got)
	}
	a.closeAnswer()
	if a.slots[1].conv != "" {
		t.Fatal("closing a temporary translation made it restorable in the session")
	}
	a.prefs.Features.Translate.ShowCard = false
	a.emptyCard = true
	a.sess = session.Snapshot{Kind: store.KindTranslate, State: session.Done}
	if got := a.sessionCardProjectionInput().Sessions; len(got) != 2 {
		t.Errorf("empty session inherited the temporary card's hidden row: %+v", got)
	}
	a.emptyCard = false
	a.openAnswer(session.Snapshot{ID: "rw", Kind: store.KindRewrite, State: session.Done, Card: true})
	if got := a.sessionCardProjectionInput().Sessions; len(got) != 2 {
		t.Errorf("the Rewrite card shows %d sessions, want 2", len(got))
	}
}

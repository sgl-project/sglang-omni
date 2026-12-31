package session

import (
	"context"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// The write target (#5577): as a voice session starts, it reads the
// focused element of the app in front once (textio.focus: no text, no
// ⌘C). Text selected in an editable field then is never overwritten
// unasked: a dictation or a translation goes to the card, whose Replace
// puts it in (deliver.ReasonReplace).
// A dictation also reads that text (Accessibility only: no ⌘C), for the
// card to quote what its Replace goes over (Snapshot.Over); where the
// focused element takes no text, the text read is a read-only selection,
// and the card's main action is Copy (Snapshot.ReadOnly).

// startFocusWait bounds how long the result waits for the start's read.
const startFocusWait = time.Second

// readStartFocus reads the focused element of a voice session's start
// app, beside the recording.
func (r *run) readStartFocus() {
	cfg := r.m.cfg
	if cfg.Text == nil || r.req.Try || r.req.Note || r.req.Task || r.req.Text != nil || r.req.Target.PID == 0 ||
		cfg.Self != 0 && r.req.Target.PID == cfg.Self {
		return
	}
	done := make(chan struct{})
	r.m.mu.Lock()
	r.focusDone = done
	r.m.mu.Unlock()
	go func() {
		defer close(done)
		ctx, cancel := context.WithTimeout(r.ctx, startFocusWait)
		defer cancel()
		f, err := cfg.Text.Focus(ctx)
		if err != nil || f.PID != r.req.Target.PID {
			return
		}
		r.m.mu.Lock()
		r.startFocus = &f
		r.m.mu.Unlock()
		if selectedIn(f) {
			r.m.update(r, func(s *Snapshot) { s.Selected = true })
		}
		// A caret in a field, or a password field: nothing to read.
		if r.req.Kind != store.KindTranscribe || cfg.Select == nil || deliver.Secure(f) || f.Editable && !selectedIn(f) {
			return
		}
		res, err := cfg.Select.Selection(ctx, proto.SelectionParams{CaretSettleMS: intp(0), PID: f.PID})
		if err == nil && res.Via != proto.ViaCopy {
			r.m.mu.Lock()
			r.over = res.Text
			r.m.mu.Unlock()
			if strings.TrimSpace(res.Text) != "" {
				r.m.update(r, func(s *Snapshot) { s.Selected, s.Over = true, res.Text })
			}
		}
	}()
}

// selectedAtStart says whether text was selected in the start app as the
// session started: in an editable field (not a password field), or
// read-only (on a page: the dictation read it, the element takes no
// text).
func (r *run) selectedAtStart() (editable, readOnly bool) {
	r.m.mu.Lock()
	done := r.focusDone
	r.m.mu.Unlock()
	if done == nil {
		return false, false
	}
	select {
	case <-done:
	case <-r.ctx.Done():
		return false, false
	case <-time.After(startFocusWait):
		return false, false
	}
	r.m.mu.Lock()
	defer r.m.mu.Unlock()
	f := r.startFocus
	switch {
	case f == nil:
		return false, false
	case selectedIn(*f):
		return true, false
	}
	return false, !f.Editable && strings.TrimSpace(r.over) != ""
}

// startRange is where the selection was in the start app's field as the
// session started, for Replace to check it is still there; nil: unknown.
func (r *run) startRange() *proto.TextRange {
	r.m.mu.Lock()
	defer r.m.mu.Unlock()
	if f := r.startFocus; f != nil && selectedIn(*f) {
		at := *f.Selection
		return &at
	}
	return nil
}

// selectedIn says whether f is an editable field (not a password field)
// with text selected.
func selectedIn(f proto.FocusResult) bool {
	return f.Editable && !deliver.Secure(f) && f.Selection != nil && f.Selection.Length > 0
}

// overText is the text the result goes over, for the card's quote ("":
// unknown).
func (r *run) overText() string {
	r.m.mu.Lock()
	defer r.m.mu.Unlock()
	return r.over
}

// translatesSelection says whether a Switch made this session Translate
// with a selection being read: it may then end without speech, and the
// selection is what it translates (run.go).
func (r *run) translatesSelection() bool {
	r.m.mu.Lock()
	defer r.m.mu.Unlock()
	return r.kindNow() == store.KindTranslate && r.req.Kind != store.KindTranslate && r.selDone != nil
}

// confirmReplace sends a result that replaces a selection to the card, to
// be confirmed there, unless the card shows it anyway; Rewrite's answer
// keeps its own card switch.
func (r *run) confirmReplace(o *finishOpts) {
	if o.replace && o.card == "" && r.kindNow() != store.KindRewrite {
		o.card = deliver.ReasonReplace
	}
}

// finishOpts say how a result is delivered: card, when set, sends it to
// the answer card without trying to insert it (the reason it shows
// there); replace replaces the selection, only in the app it was made in
// (deliver.Request.Replace).
type finishOpts struct {
	card    deliver.Reason
	replace bool
	over    string // the text replace goes over, for the card's quote ("": unknown)
	// overAt is where that selection was (nil: unknown); readOnly: the
	// selection takes no text, the card's main action is Copy.
	overAt   *proto.TextRange
	readOnly bool
}

// A failed automatic replacement may be retried from the card. Preserve
// the original binding even when the first paste never ran.
func (o finishOpts) bindCard(s *Snapshot) {
	s.Replace, s.Over, s.OverAt, s.ReadOnly = o.replace, o.over, o.overAt, o.readOnly
}

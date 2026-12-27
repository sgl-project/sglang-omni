package session

import (
	"context"
	"slices"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// selectionSettleMS, selectionPollMS and selectionModifierWaitMS: the
// helper's waits around a selection read. A caret-only reading waits out
// a settle for a selection made with ⌘A in the shortcut's motion (#4467);
// the helper's ⌘C waits for the shortcut's held modifiers to lift, so the
// app reads ⌘C and not a key that copies nothing (#3835).
const (
	selectionSettleMS       = 600
	selectionPollMS         = 60
	selectionModifierWaitMS = 800
	selectionOverheadMS     = 300
	// selectionCopyMS is the selection read's ⌘C budget, sent explicitly
	// so the deadline arithmetic does not depend on the helper's default.
	selectionCopyMS = 300
)

// intp is v's address: the selection params carry their budgets as
// pointers, so an explicit 0 reaches the helper (nil is its default).
func intp(v int) *int { return &v }

// taskSelection reads a task's selection while the user speaks, as
// Rewrite's is read: the task takes it along as its context, and no
// picture is taken. listened is to close when the recording ends.
func (r *run) taskSelection() (done chan string, listened chan struct{}) {
	done, listened = make(chan string, 1), make(chan struct{})
	go func() { done <- r.readSelection(listened) }()
	return done, listened
}

// awaitSelection is the selection a read that runs beside the recording
// found ("" for none, and for a nil done: nothing was read); false when
// the session was cancelled meanwhile, which then has ended.
func (r *run) awaitSelection(done <-chan string) (string, bool) {
	if done == nil {
		return "", true
	}
	select {
	case sel := <-done:
		return sel, true
	case <-r.ctx.Done():
		r.endCancelled(nil)
		return "", false
	}
}

// readSelection reads the selected text of the app in front (Translate,
// Rewrite, a task) and puts it in the snapshot; "" for none, or when it could
// not be read (the session goes on without one). listened, Rewrite's and
// a task's, closes when the recording ends; nil reads once.
func (r *run) readSelection(listened <-chan struct{}) string {
	return r.readSelectionIn(r.selectionSource(), selectionSettleMS, listened)
}

// readSelectionIn is readSelection in the app source, a caret-only reading
// waiting settleMS for the selection.
func (r *run) readSelectionIn(source proto.App, settleMS int, listened <-chan struct{}) string {
	var field string
	defer r.m.update(r, func(s *Snapshot) {
		s.ReadingSelection = false
		s.TaskField = field
	})
	if text := r.req.Selection; text != "" {
		r.m.update(r, func(s *Snapshot) { s.Selection, s.SelectionVia = text, "card" })
		return text
	}
	cfg := r.m.cfg
	timeout, params := cfg.ReadTimeout, proto.SelectionParams{
		AllowCopy:      !r.req.SelectionWithoutCopy && AllowCopy(source.BundleID),
		CopyTimeoutMS:  selectionCopyMS,
		CaretSettleMS:  intp(settleMS),
		CaretPollMS:    intp(selectionPollMS),
		ModifierWaitMS: intp(selectionModifierWaitMS),
		PID:            source.PID,
	}
	if r.kindNow() == store.KindRewrite || r.req.Task {
		// A Rewrite answer can also be handed to a task.
		params.BindTaskField = r.req.Task || r.settings.Features.TasksOn
		timeout, params.CopyTimeoutMS = cfg.RewriteReadTimeout, rewriteCopyMS
	}
	read := func() (proto.SelectionResult, error) {
		ctx, cancel := context.WithTimeout(r.ctx, timeout)
		defer cancel()
		return cfg.Select.Selection(ctx, params)
	}
	res, err := read()
	// Rewrite reads while the user speaks: with the shortcut's keys still
	// down (Option of a held Option+C) the helper skips the ⌘C, so read
	// again until they lift, the last time once the recording ends (VX-141).
	for last := false; listened != nil && err == nil && !last && copySkipped(res.Steps); res, err = read() {
		select {
		case <-r.ctx.Done():
			return ""
		case <-listened:
			last = true
		case <-time.After(selectionRetry):
		}
	}
	if err != nil {
		if r.ctx.Err() == nil {
			r.logf("warning", "reading the selection: %v", err)
		}
		return ""
	}
	field = res.TaskField
	text := res.Text
	trimmed := strings.TrimSpace(text)
	if trimmed == "" {
		// The helper's steps say which reading found nothing (#3835).
		r.logf("info", "no selection (%s, %.0f ms; %s)", res.Via, res.MS, strings.Join(res.Steps, ", "))
		return ""
	}
	if kind := r.kindNow(); kind == store.KindRewrite && !r.settings.Privacy.SendClipboardImage {
		r.clip = nil
	} else if kind == store.KindRewrite {
		switch {
		case len(res.Image) > 0 && (trimmed == "[Image]" || r.settings.Privacy.SendClipboardImageWithSelection):
			// The copy fallback returns the newly selected image before it
			// restores the clipboard, never an earlier copied image.
			r.clip = res.Image
		case trimmed == "[Image]" || !r.settings.Privacy.SendClipboardImageWithSelection:
			// Text takes the text path by default. A placeholder without a
			// newly decoded image never revives the earlier clipboard image.
			r.clip = nil
		}
	}
	if r.inConversation(trimmed) {
		r.logf("info", "the selection is in the conversation already")
		return ""
	}
	r.logf("info", "selection: %s via %s in %.0f ms", r.logText(text), res.Via, res.MS)
	r.m.update(r, func(s *Snapshot) { s.Selection, s.SelectionVia = text, res.Via })
	return text
}

// Quote makes text, selected while session id records its Ask, the text the
// question is about, in place of the one selected before. It reports
// whether it took.
func (m *Manager) Quote(id, text, via string) bool {
	m.mu.Lock()
	r, snap := m.find(id)
	if r == nil || r.ended || r.kindFixed || r.kindNow() != store.KindRewrite || snap.State != Recording || snap.ReadingSelection || r.inConversation(text) {
		m.mu.Unlock()
		return false
	}
	r.quoted = text
	m.mu.Unlock()
	return m.update(r, func(s *Snapshot) { s.Selection, s.SelectionVia = text, via })
}

// StopIn stops session id's recording from the app front: with nothing
// selected so far, the selection is read there once more, with a ⌘C where
// Accessibility shows none (a terminal), since the user may have made it
// after the Ask began.
func (m *Manager) StopIn(id string, front proto.App) {
	m.mu.Lock()
	r, snap := m.find(id)
	again := r != nil && snap.State == Recording && !r.kindFixed && r.kindNow() == store.KindRewrite && snap.Selection == "" &&
		m.cfg.Select != nil && front.PID != 0 && front.PID != m.cfg.Self
	if again {
		r.selectAgain = front
	}
	m.mu.Unlock()
	if again { // before the card takes the front, which the ⌘C needs
		m.update(r, func(s *Snapshot) { s.ReadingSelection = true })
	}
	m.Stop(id)
}

// latestSelection is what an Ask is about once its recording ended: the
// text quoted meanwhile (Quote), else sel, else what StopIn's app has.
func (r *run) latestSelection(sel string) string {
	r.m.mu.Lock()
	quoted, again := r.quoted, r.selectAgain
	r.m.mu.Unlock()
	switch {
	case quoted != "":
		if !r.settings.Privacy.SendClipboardImageWithSelection {
			r.clip = nil // text goes without the copied picture (readSelection)
		}
		return quoted
	case again.PID == 0:
		return sel
	case sel != "":
		r.m.update(r, func(s *Snapshot) { s.ReadingSelection = false })
		return sel
	}
	return r.readSelectionIn(again, 0, nil)
}

// inConversation: a follow-up's text selected before is in the
// conversation already (#3816).
func (r *run) inConversation(text string) bool {
	return slices.ContainsFunc(r.req.Previous, func(t compose.Turn) bool { return strings.TrimSpace(t.Selection) == strings.TrimSpace(text) })
}

// selectionRetry spaces Rewrite's reads while the shortcut's keys are
// down; each read already waits selectionModifierWaitMS for them.
const selectionRetry = 100 * time.Millisecond

// copySkipped: the helper skipped its ⌘C because keys were held.
func copySkipped(steps []string) bool {
	return slices.ContainsFunc(steps, func(s string) bool { return strings.HasPrefix(s, "copy: skipped") })
}

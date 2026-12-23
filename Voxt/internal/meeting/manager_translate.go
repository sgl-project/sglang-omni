package meeting

import (
	"context"
	"slices"
	"strings"
)

func (m *Manager) initTranslator() {
	if m.translator != nil {
		m.translator.Reset()
		return
	}
	if m.cfg.LLM == nil {
		return
	}
	tr := &LiveTranslator{input: m.speechInput}
	tr.OnDone = func(gen uint64, segIdx int, text string) { m.applyTranslation(tr, gen, segIdx, text) }
	m.translator = tr
	tr.Reset()
}

func (m *Manager) refreshTranslatorTarget() {
	if m.translator == nil {
		return
	}
	target := strings.TrimSpace(m.snap.Translate)
	if target == "" {
		m.translator.Reset()
		return
	}
	var chat TranslationChat
	if m.cfg.LLM != nil {
		if c, err := m.cfg.LLM(context.Background(), m.cfg.Settings().LLM); err == nil {
			chat = c
		}
	}
	m.translator.SetTarget(target, m.translateMain, chat)
	// The lines already shown are translated too: turned on late, or after
	// captions (12-16), the card read half its lines untranslated.
	var shown []Segment
	for _, s := range m.snap.Segments {
		if s.Translation == "" && strings.TrimSpace(s.Text) != "" {
			shown = append(shown, s)
		}
	}
	m.translator.Backfill(shown)
}

// applyTranslation shows and stores text unless tr was replaced or reset
// since it asked (gen): a discarded meeting's reply, or one for an earlier
// target, never lands on the line that now has that index.
func (m *Manager) applyTranslation(tr *LiveTranslator, gen uint64, segIdx int, text string) {
	ctx := context.Background()
	m.mu.Lock()
	if m.translator != tr || tr.Gen() != gen {
		m.mu.Unlock()
		return
	}
	seq := m.seq
	segs := slices.Clone(m.snap.Segments) // snapshots handed out keep theirs
	for i := range segs {
		if segs[i].StoreIdx == segIdx {
			segs[i].Translation = text
		}
	}
	m.snap.Segments = segs
	s := m.snap
	m.mu.Unlock()
	m.notify(s)
	_ = m.cfg.Store.UpdateSegmentTranslation(ctx, seq, segIdx, text)
}

// SetTranslate toggles live translation: target is the language ("" =
// off); main is the user's main language when target is Automatic, so a
// line already in target goes into main (LiveTranslator.Main).
func (m *Manager) SetTranslate(id, target, main string) error {
	m.mu.Lock()
	if err := m.requireID(id); err != nil {
		m.mu.Unlock()
		return err
	}
	if target == "" {
		main = ""
	}
	if m.snap.Translate == target && m.translateMain == main {
		m.mu.Unlock()
		return nil
	}
	m.captionGen++
	m.snap.CaptionMissed = false
	m.snap.Captions = slices.Clone(m.snap.Captions)
	for i := range m.snap.Captions {
		m.snap.Captions[i].Translation = ""
	}
	// Backfill the card in the new language, never reuse a previous target.
	m.snap.Segments = slices.Clone(m.snap.Segments)
	for i := range m.snap.Segments {
		m.snap.Segments[i].Translation = ""
	}
	m.snap.Translate = target
	m.snap.AutomaticTarget = main != ""
	m.translateMain = main
	m.refreshTranslatorTarget()
	s := m.snap
	m.mu.Unlock()
	m.notify(s)
	return nil
}

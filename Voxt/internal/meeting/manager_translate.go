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
	m.translator = &LiveTranslator{
		OnDone: m.applyTranslation,
	}
	m.translator.Reset()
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
	m.translator.Enqueue(shown)
}

func (m *Manager) applyTranslation(segIdx int, text string) {
	ctx := context.Background()
	m.mu.Lock()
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

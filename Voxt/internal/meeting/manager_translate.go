package meeting

import (
	"context"
	"slices"
	"strings"
)

func (c Config) others() []string {
	if c.Others == nil {
		return nil
	}
	return c.Others()
}

func (m *Manager) initTranslator() {
	if m.translator != nil {
		m.translator.Reset()
		return
	}
	if m.cfg.LLM == nil {
		return
	}
	tr := &LiveTranslator{Others: m.cfg.others, input: m.speechInput}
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
	m.translationMu.Lock()
	m.mu.Lock()
	if m.translator != tr || tr.Gen() != gen {
		m.mu.Unlock()
		m.translationMu.Unlock()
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
	m.mu.Unlock()
	_ = m.cfg.Store.UpdateSegmentTranslation(ctx, seq, segIdx, text)
	m.translationMu.Unlock()
	m.notify(m.Current())
}

// SetTranslate toggles live translation: target is the language ("" =
// off); main is the user's main language when target is Automatic, so a
// line already in target goes into main (LiveTranslator.Main).
func (m *Manager) SetTranslate(id, target, main string) error {
	m.translationMu.Lock()
	s, changed, err := m.changeTranslation(id, target, main)
	m.translationMu.Unlock()
	if changed {
		m.notify(s)
	}
	return err
}

func (m *Manager) changeTranslation(id, target, main string) (Snapshot, bool, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.requireID(id); err != nil {
		return Snapshot{}, false, err
	}
	if target == "" {
		main = ""
	}
	if m.snap.Translate == target && m.translateMain == main {
		return Snapshot{}, false, nil
	}
	key := [2]string{target, main}
	if target != "" && key != m.translationCache {
		// Clear even rows outside the live snapshot. No earlier write can land after this.
		if m.translationCache[0] != "" && m.seq > 0 {
			seq := m.seq
			m.mu.Unlock()
			err := m.cfg.Store.ClearSegmentTranslations(context.Background(), seq)
			m.mu.Lock()
			if err != nil {
				return Snapshot{}, false, err
			}
			if m.seq != seq || m.id != id {
				return Snapshot{}, false, ErrNoMeeting
			}
		}
		m.translationCache = key
		m.snap.Segments = slices.Clone(m.snap.Segments)
		for i := range m.snap.Segments {
			m.snap.Segments[i].Translation = ""
		}
	}
	m.captionGen++
	m.snap.CaptionMissed = false
	m.snap.Captions = slices.Clone(m.snap.Captions)
	for i := range m.snap.Captions {
		m.snap.Captions[i].Translation = ""
	}
	m.snap.Translate = target
	m.snap.AutomaticTarget = main != ""
	m.translateMain = main
	m.refreshTranslatorTarget()
	return m.snap, true, nil
}

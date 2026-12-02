package meeting

import (
	"context"
	"fmt"
	"maps"
	"strings"
)

// RenameSpeakers sets names the user typed for numbered voices (s1, s2…),
// during the meeting or any time after. An empty name clears it. A typed name
// stays: names read from the meeting window never replace it.
func (m *Manager) RenameSpeakers(ctx context.Context, id string, names map[string]string) error {
	if id == "" {
		return fmt.Errorf("meeting: missing id")
	}
	clean := map[string]string{}
	for voice, name := range names {
		if voice == "" || voice == "me" {
			continue // only the other side's voices are numbered
		}
		clean[voice] = cleanSpeakerName(name)
	}
	if len(clean) == 0 {
		return nil
	}
	m.mu.Lock()
	live := m.id == id && m.state.Active()
	var snapshot Snapshot
	if live {
		if m.speakers.names == nil {
			m.speakers.names = map[string]string{}
		}
		if m.speakers.typed == nil {
			m.speakers.typed = map[string]bool{}
		}
		for voice, name := range clean {
			m.speakers.typed[voice] = true
			delete(m.speakers.ambiguous, voice)
			if name == "" {
				delete(m.speakers.names, voice)
			} else {
				m.speakers.names[voice] = name
			}
		}
		m.snap.Speakers = maps.Clone(m.speakers.names)
		snapshot = m.snap
	}
	m.mu.Unlock()
	if live {
		m.notify(snapshot)
	}
	// The stored row may already exist (it does once recording starts);
	// Finish writes the live names again, so both stay in step.
	mt, _, err := m.cfg.Store.Meeting(ctx, id)
	if err != nil {
		if live {
			return nil // not stored yet: Finish saves the names
		}
		return err
	}
	stored := speakerNames(mt.Speakers)
	if stored == nil {
		stored = map[string]string{}
	}
	for voice, name := range clean {
		if strings.TrimSpace(name) == "" {
			delete(stored, voice)
		} else {
			stored[voice] = name
		}
	}
	mt.Speakers = speakerNamesJSON(stored)
	return m.cfg.Store.UpdateMeeting(ctx, mt)
}

package meeting

import (
	"context"
	"fmt"
	"maps"
	"strconv"
	"strings"
)

// IsNumberedSpeaker reports whether a voice has a confirmed, renameable ID.
func IsNumberedSpeaker(voice string) bool {
	return speakerNumber(voice) != 0
}

func speakerNumber(voice string) int {
	number, ok := strings.CutPrefix(voice, "s")
	n, err := strconv.Atoi(number)
	if !ok || err != nil || n <= 0 || strconv.Itoa(n) != number {
		return 0
	}
	return n
}

// RenameSpeakers sets names the user typed for numbered voices (s1, s2…),
// during the meeting or any time after. An empty name clears it.
func (m *Manager) RenameSpeakers(ctx context.Context, id string, names map[string]string) error {
	if id == "" {
		return fmt.Errorf("meeting: missing id")
	}
	clean := map[string]string{}
	for voice, name := range names {
		if !IsNumberedSpeaker(voice) {
			continue // No self, tentative or unnumbered labels.
		}
		clean[voice] = cleanSpeakerName(name)
		if clean[voice] == "" && name != "" {
			return fmt.Errorf("meeting: invalid speaker name")
		}
	}
	if len(clean) == 0 {
		return nil
	}
	if err := m.cfg.Store.RenameSpeakers(ctx, id, clean); err != nil {
		return err
	}
	m.mu.Lock()
	live := m.id == id && m.state.Active()
	var snapshot Snapshot
	if live {
		if m.speakers.names == nil {
			m.speakers.names = map[string]string{}
		}
		for voice, name := range clean {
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
	return nil
}

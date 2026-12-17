package meeting

import (
	"context"
	"fmt"
	"strings"
	"time"
)

// A presentation logs when each step of its captions last ran, so a trial
// whose captions stop names the step that stopped. No caption text.
var captionDiagEvery = 30 * time.Second // a var: tests shorten it

const (
	// loudDBFS is a level above a quiet room's: the track hears something.
	loudDBFS = -50
	// trackErrorLogEvery logs a track's first recognition error, then one in this many.
	trackErrorLogEvery = 100
)

type trackDiag struct {
	pcm, loud, speech, partial, commit time.Time
	lang                               string
	errors                             int
}

type captionDiag struct {
	tracks                                                 map[Source]*trackDiag
	queued, returned, published, failed, timeouts, dropped int
	lastPublished, rendered                                time.Time
	renderedID                                             string
}

func (d *captionDiag) track(src Source) *trackDiag {
	if d.tracks == nil {
		d.tracks = map[Source]*trackDiag{}
	}
	if d.tracks[src] == nil {
		d.tracks[src] = &trackDiag{}
	}
	return d.tracks[src]
}

// line is d at now for the sources mode records, ages in whole seconds ("-": never).
func (d *captionDiag) line(now time.Time, mode Mode, queue int) string {
	age := func(at time.Time) string {
		if at.IsZero() {
			return "-"
		}
		return fmt.Sprintf("%.0fs", now.Sub(at).Seconds())
	}
	var b strings.Builder
	b.WriteString("captions:")
	for _, src := range mode.Sources() {
		t := d.track(src)
		fmt.Fprintf(&b, " %s[lang=%q pcm=%s loud=%s speech=%s asr=%s commit=%s errors=%d]",
			src, t.lang, age(t.pcm), age(t.loud), age(t.speech), age(t.partial), age(t.commit), t.errors)
	}
	fmt.Fprintf(&b, " queue=%d queued=%d returned=%d published=%d failed=%d timeouts=%d dropped=%d publish=%s rendered=%s %s",
		queue, d.queued, d.returned, d.published, d.failed, d.timeouts, d.dropped, age(d.lastPublished), d.renderedID, age(d.rendered))
	return b.String()
}

func (m *Manager) logf(format string, args ...any) {
	if m.cfg.Log != nil {
		m.cfg.Log(fmt.Sprintf(format, args...))
	}
}

func (m *Manager) logCaptionDiag(ctx context.Context, id string) {
	tick := time.NewTicker(captionDiagEvery)
	defer tick.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
			m.mu.Lock()
			line := m.diag.line(m.cfg.Now(), m.mode, len(m.captions))
			m.mu.Unlock()
			m.logf("meeting %s %s", id, line)
		}
	}
}

// NoteRendered is the overlay drawing caption id.
func (m *Manager) NoteRendered(id string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if id != m.diag.renderedID {
		m.diag.renderedID, m.diag.rendered = id, m.cfg.Now()
	}
}

// SetSpeechLang is the meeting's spoken language changed while it records:
// its streams reopen with it (Live.LangNow). Captions only: an ordinary
// meeting keeps the language it started with.
func (m *Manager) SetSpeechLang(lang string) {
	m.mu.Lock()
	if m.captions != nil {
		m.speechLang, m.speechLangSet = lang, true
	}
	m.mu.Unlock()
}

// SpokenLang is spokenLang, for tests outside the package.
func (m *Manager) SpokenLang(fallback string) string { return m.spokenLang(fallback) }

// spokenLang is SetSpeechLang's language once set, else fallback (the track's own).
func (m *Manager) spokenLang(fallback string) string {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.speechLangSet {
		return m.speechLang
	}
	return fallback
}

func (m *Manager) noteTrackLang(src Source, lang string) {
	m.mu.Lock()
	m.diag.track(src).lang = lang
	m.snap.SpeechLang = lang
	s := m.snap
	m.mu.Unlock()
	m.logf("meeting track %s: recognition stream opened, language %q", src, lang)
	m.notify(s)
}

func (m *Manager) noteTrackError(src Source, err error) {
	m.mu.Lock()
	t := m.diag.track(src)
	t.errors++
	n := t.errors
	m.mu.Unlock()
	if n%trackErrorLogEvery == 1 {
		m.logf("meeting track %s: recognition failed (%d so far): %v", src, n, err)
	}
}

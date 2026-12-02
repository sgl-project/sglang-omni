package meeting

// Video zones: a meeting held in a native app (Zoom, Teams, Lark…) also
// measures the level of the sound the Mac plays without that app
// (capture.others). Where that level carries nearly all of the system
// track's, for half a minute or more, the sound came from another app, a
// video someone plays: the lines there form a zone, shown apart and
// summarized apart, never given to a speaker. A browser meeting, or one
// whose app is unknown, measures nothing and gets no zones, so a call's own
// voices are never taken for a video.

import (
	"context"
	"strconv"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

// levelPoint is one capture.level: when it arrived on the meeting's
// timeline and its RMS in dBFS.
type levelPoint struct {
	at time.Duration
	db float64
}

// mediaCapture is the meeting's level timelines for its zones.
type mediaCapture struct {
	app    string // the meeting app's bundle id; "" measures nothing
	system []levelPoint
	others []levelPoint
	job    string
	audio  session.Audio
	cancel context.CancelFunc
	done   chan struct{}
}

// mediaLevelHz is how often capture.others reports its level.
const mediaLevelHz = 10

// sourceOthers names capture.others' jobs on the timeline.
const sourceOthers Source = "others"

// noteSystemLevel keeps the system track's level for zones. Both levels
// are timed by when they arrive: the audio's own clock of an idle tap was
// seen to run seconds ahead of the other's, and arrival is within 0.1 s.
// Under mu.
func (m *Manager) noteSystemLevel(l *proto.LevelParams) {
	if m.media.app != "" && m.timeline != nil {
		m.media.system = append(m.media.system, levelPoint{m.timeline.Elapsed(), l.RMS})
	}
}

// startOthers measures the sound of every app but the meeting app's, best
// effort: without it the meeting has no zones.
func (m *Manager) startOthers(ctx context.Context) {
	m.mu.Lock()
	if m.media.app == "" || m.cfg.Others == nil || m.media.cancel != nil {
		m.mu.Unlock()
		return
	}
	audio := m.cfg.Others(m.media.app)
	if audio == nil {
		m.mu.Unlock()
		return
	}
	m.jobGen++
	job := m.id + "/others/" + strconv.Itoa(m.jobGen)
	ctx, cancel := context.WithCancel(ctx)
	done := make(chan struct{})
	m.media.job, m.media.audio, m.media.cancel, m.media.done = job, audio, cancel, done
	if m.timeline != nil {
		m.timeline.Begin(sourceOthers, job, m.timeline.Elapsed())
	}
	m.mu.Unlock()
	go func() {
		defer close(done)
		_, _ = audio.Record(ctx, job, proto.CaptureParams{LevelHz: mediaLevelHz}, func(ev session.AudioEvent) {
			if ev.Level == nil || ev.Level.Job != job {
				return
			}
			m.mu.Lock()
			if m.media.job == job && m.timeline != nil {
				m.media.others = append(m.media.others, levelPoint{m.timeline.Elapsed(), ev.Level.RMS})
			}
			m.mu.Unlock()
		})
	}()
}

// stopOthersLocked ends capture.others without waiting for it. Under mu.
func (m *Manager) stopOthersLocked() {
	if m.media.cancel == nil {
		return
	}
	job, audio, cancel := m.media.job, m.media.audio, m.media.cancel
	m.media.job, m.media.audio, m.media.cancel, m.media.done = "", nil, nil, nil
	go func() {
		stop, done := context.WithTimeout(context.Background(), 2*time.Second)
		defer done()
		_ = audio.Stop(stop, job)
		cancel()
	}()
}

// takeMediaSpans ends capture.others and turns the two timelines into the
// stretches where other apps' sound filled the system track. Under mu.
func (m *Manager) takeMediaSpans() []span {
	m.stopOthersLocked()
	spans := mediaSpans(m.media.system, m.media.others)
	m.media = mediaCapture{}
	return spans
}

// pendingZones holds the spans of meetings whose lines are not final yet,
// by meeting id, until their zones are written.
type pendingZones struct {
	mu    sync.Mutex
	spans map[string][]span
}

func (p *pendingZones) put(id string, s []span) {
	if len(s) == 0 {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.spans == nil {
		p.spans = map[string][]span{}
	}
	p.spans[id] = s
}

func (p *pendingZones) take(id string) []span {
	p.mu.Lock()
	defer p.mu.Unlock()
	s := p.spans[id]
	delete(p.spans, id)
	return s
}

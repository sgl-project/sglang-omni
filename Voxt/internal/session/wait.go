package session

import (
	"context"
	"sync/atomic"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// Wait is what a session waits for before its recording works in full
// (Snapshot.Waiting).
type Wait string

const (
	WaitNone Wait = ""
	// WaitMic: the microphone has given no audio yet (capture.started
	// has not come), or only digital silence (noteStart): what is said
	// meanwhile is not recorded. It takes 150–400 ms; 5.9 s once on
	// 10-20, while three models loaded; 1.2–1.7 s more on a Bluetooth
	// headset that was playing (#4893).
	WaitMic Wait = "mic"
	// WaitModel: the speech model is still starting (its stream is not
	// open, or the services are not resolved): the recording goes on and
	// is sent to it once it is ready, so the live text comes late. Also
	// after Stop, while recognition waits for it.
	WaitModel Wait = "model"
)

// slowMic is a microphone start worth a warning in the log.
const slowMic = time.Second

// silentStartMax is how much digital silence at the start of a recording
// still counts as the microphone starting. A Bluetooth headset that was
// playing gives its first buffers at once and then exact zeros while it
// changes to its call mode (#4893: 1.2–1.7 s on AirPods, speech at full
// level right after). Longer is an input that is muted or dead, which is
// not a start.
const silentStartMax = 5 * time.Second

// silentStartWindow is how far into a recording its digital silence may
// begin and still be the microphone starting: the headset's first buffer
// can carry sound from before the change (on AirPods: one 100 ms frame
// at -57 dBFS, then 1.4 s of zeros, then speech). After it, exact
// zeros are the user's mute, not a start.
const silentStartWindow = 500 * time.Millisecond

// micStart is how far the microphone's start has come in the
// recording's audio.
type micStart int

const (
	// micOpening: no digital silence so far, and less than
	// silentStartWindow of sound.
	micOpening micStart = iota
	// micSilent: digital silence since.
	micSilent
	// micLive: started (or silent past silentStartMax): followed no more.
	micLive
)

// silentStart follows the microphone's start in the recording's audio
// (noteStart). All fields except undecided are accessed on the capture
// callback goroutine only (and noteStartEnded after Record returns).
type silentStart struct {
	state         micStart
	sound, silent time.Duration
	// startedAt: capture.started; zero when the audio came first.
	startedAt time.Time
	// undecided: capture.started came and its first frame has not, so
	// whether the microphone has started is not known yet (waitOf: 100 ms
	// that are not worth "Starting the microphone…").
	undecided atomic.Bool
}

// heard reports whether the audio so far says the microphone has started.
func (l *silentStart) heard() bool {
	return l.state == micLive || l.state == micOpening && l.sound > 0
}

// noteStarted handles capture.started: records Device, FellBack, and
// CapturedAt, while deferring HeardAt until the first non-silent PCM frame
// (noteStart) unless real audio already arrived. Updates undecided and
// Waiting atomically under Manager.mu so WaitMic never stays stale across
// the first frame.
func (r *run) noteStarted(st *proto.CaptureStartedParams) {
	l := &r.mic
	at := r.now()
	l.startedAt = at
	heard := l.heard()
	undecided := !heard && l.state == micOpening
	r.m.update(r, func(s *Snapshot) {
		l.undecided.Store(undecided)
		s.Device, s.FellBack = st.DeviceName, st.FellBack
		if s.CapturedAt.IsZero() {
			s.CapturedAt = at
		}
		if heard && s.HeardAt.IsZero() {
			s.HeardAt = at
		}
		s.Waiting = r.waitOf(s)
	})
}

// noteStart follows the start of the recording in its audio: the
// microphone has started (Snapshot.HeardAt) with its first frame of
// sound, and while its frames, from within silentStartWindow on, are
// digital silence it has not (the snapshot waits for it, WaitMic), up to
// silentStartMax. A microphone that works has a noise floor, so
// silentStartWindow of its audio ends this. A frame of sound before the
// silence counts as started until the silence comes.
func (r *run) noteStart(pcm []byte) {
	l := &r.mic
	if l.state == micLive || len(pcm) == 0 {
		return
	}
	n := time.Duration(len(pcm)) * time.Second / asr.BytesPerSecond
	silent := digitalSilence(pcm)
	switch {
	case !silent && l.state == micOpening:
		first := l.sound == 0
		if l.sound += n; l.sound >= silentStartWindow {
			l.state = micLive
		}
		if first && !l.startedAt.IsZero() {
			r.setHeard(l.startedAt)
		}
	case silent && l.silent+n < silentStartMax:
		first := l.state == micOpening
		if l.state, l.silent = micSilent, l.silent+n; first {
			r.setHeard(time.Time{})
		}
	case silent:
		l.state, l.silent = micLive, l.silent+n
		r.setHeard(r.now())
		r.logf("warning", "%s gave only digital silence for %v: muted or not working", r.micName(), l.silent.Round(10*time.Millisecond))
	default:
		l.state = micLive
		r.setHeard(r.now())
		r.logf("info", "%s gave %v of digital silence before its first sound: what was said then is not recorded", r.micName(), l.silent.Round(10*time.Millisecond))
	}
}

// noteStartEnded is called when capture finishes: a recording that ended
// inside its silent start logs how much digital silence it received.
func (r *run) noteStartEnded() {
	if l := &r.mic; l.state == micSilent {
		r.logf("warning", "%s gave only digital silence, %v, until the recording ended", r.micName(), l.silent.Round(10*time.Millisecond))
	}
}

// setHeard clears undecided, sets Snapshot.HeardAt, and refreshes
// Snapshot.Waiting atomically under Manager.mu so noteWait cannot observe
// undecided=false before HeardAt is published.
func (r *run) setHeard(at time.Time) {
	r.m.update(r, func(s *Snapshot) {
		r.mic.undecided.Store(false)
		s.HeardAt = at
		if !at.IsZero() && s.CapturedAt.IsZero() {
			s.CapturedAt = at
		}
		s.Waiting = r.waitOf(s)
	})
}

// micName is the input's name for the log.
func (r *run) micName() string {
	if name := r.m.snapshot(r).Device; name != "" {
		return name
	}
	return "the microphone"
}

// digitalSilence reports whether every byte of pcm is zero (exact digital
// silence, which no working microphone gives because of its noise floor).
// Zero allocations; exits immediately on the first non-zero byte.
func digitalSilence(pcm []byte) bool {
	for _, b := range pcm {
		if b != 0 {
			return false
		}
	}
	return true
}

// waitOf is what s waits for: nothing before Config.WaitNote passed (a
// short wait is not worth a word), the microphone while recording
// without audio, then the speech model while it starts (r.opening).
func (r *run) waitOf(s *Snapshot) Wait {
	if !r.waitDue.Load() {
		return WaitNone
	}
	switch {
	case s.State == Recording && s.HeardAt.IsZero() && !r.mic.undecided.Load():
		return WaitMic
	case (s.State == Recording || s.State == Recognizing) && r.opening.Load():
		return WaitModel
	}
	return WaitNone
}

// noteWait updates Snapshot.Waiting.
func (r *run) noteWait() {
	r.m.update(r, func(s *Snapshot) {
		if w := r.waitOf(s); w != s.Waiting {
			s.Waiting = w
		}
	})
}

// setOpening records whether the speech model is still starting, and
// what the snapshot waits for.
func (r *run) setOpening(v bool) {
	if r.opening.Swap(v) != v {
		r.noteWait()
	}
}

// waitTimer fires once Config.WaitNote has passed since the session
// started (nil channel when it has).
func (r *run) waitTimer(started time.Time) <-chan time.Time {
	left := r.m.cfg.WaitNote - r.now().Sub(started)
	if left <= 0 {
		r.waitDue.Store(true)
		return nil
	}
	return time.After(left)
}

// openBound bounds the wait for a stream still opening at Stop: the
// recognition limit (actx), or a local model's own start bound when longer
// (asr.Caps.Start), after which the limit counts from when it is ready.
func (r *run) openBound(actx context.Context) (octx context.Context, ready func() context.Context, stop func()) {
	start := r.svc.ASR.Caps().Start
	if start <= r.asrLimit {
		return actx, func() context.Context { return actx }, func() {}
	}
	octx, ocancel := context.WithTimeout(r.ctx, start)
	rcancel := context.CancelFunc(func() {})
	ready = func() context.Context {
		var rctx context.Context
		rctx, rcancel = context.WithTimeout(r.ctx, r.asrLimit)
		return rctx
	}
	return octx, ready, func() { ocancel(); rcancel() }
}

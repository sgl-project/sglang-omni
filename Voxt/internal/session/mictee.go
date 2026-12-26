package session

import (
	"context"
	"errors"
	"slices"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// MicTee is the microphone of a recording that runs for long (a
// meeting's), which others can hear while it does: the helper records one
// capture.start at a time, so a dictation begun during a meeting got
// "busy". Record is the long recording's; Listener is the Audio of the
// others.
type MicTee struct {
	Audio    Audio // the microphone
	playback echoReference

	mu      sync.Mutex
	started *proto.CaptureStartedParams // of the recording that runs; nil when none does, or until it starts
	ready   chan struct{}               // of the recording that runs: closed once it started or ended
	taps    map[string]*micTap
}

// micTap is one listener: the events it has still to hand on.
type micTap struct {
	mu     sync.Mutex
	queue  []AudioEvent
	wake   chan struct{} // 1 deep: the queue has events
	stop   chan struct{} // closed by Stop
	ended  chan struct{} // closed when the recording it heard ended
	reason string        // set before ended closes: how that recording ended,
	err    error         // and the error that ended it
	stopMu sync.Once
}

func (t *MicTee) Record(ctx context.Context, id string, p proto.CaptureParams, fn func(AudioEvent)) (proto.CaptureResult, error) {
	ready := make(chan struct{})
	var once sync.Once
	t.mu.Lock()
	// A second start (for example a reconnect) must not replace the
	// active recording and detach all its listeners when it fails.
	if t.ready != nil {
		t.mu.Unlock()
		return proto.CaptureResult{}, proto.Errorf(proto.CodeBusy, "A microphone recording is already running")
	}
	t.ready = ready
	t.mu.Unlock()
	res, err := t.Audio.Record(ctx, id, p, func(ev AudioEvent) {
		fn(ev)
		t.mu.Lock()
		defer t.mu.Unlock()
		if ev.Started != nil {
			started := *ev.Started
			t.started = &started
			once.Do(func() { close(ready) })
			return
		}
		for _, tap := range t.taps {
			tap.push(ev)
		}
	})
	t.mu.Lock()
	t.started, t.ready = nil, nil
	once.Do(func() { close(ready) })
	for _, tap := range t.taps {
		tap.reason = res.Reason
		if !errors.Is(err, context.Canceled) { // a meeting discarded is no failure of the listener's
			tap.err = err
		}
		close(tap.ended)
	}
	t.taps = nil
	t.mu.Unlock()
	return res, err
}

func (t *MicTee) Stop(ctx context.Context, id string) error { return t.Audio.Stop(ctx, id) }

// Listener records from the microphone like t.Audio, except while t's
// recording runs: then it hears that one instead of starting its own.
func (t *MicTee) Listener() Audio { return micListener{t} }

type micListener struct{ t *MicTee }

func (l micListener) Record(ctx context.Context, id string, p proto.CaptureParams, fn func(AudioEvent)) (proto.CaptureResult, error) {
	t := l.t
	t.mu.Lock()
	ready := t.ready
	if ready == nil {
		t.mu.Unlock()
		return t.Audio.Record(ctx, id, p, fn)
	}
	// The tap before the wait: a Stop while the recording starts must find it.
	tap := &micTap{wake: make(chan struct{}, 1), stop: make(chan struct{}), ended: make(chan struct{})}
	if t.taps == nil {
		t.taps = map[string]*micTap{}
	}
	t.taps[id] = tap
	t.mu.Unlock()
	drop := func() {
		t.mu.Lock()
		if t.taps[id] == tap {
			delete(t.taps, id)
		}
		t.mu.Unlock()
	}
	defer drop()

	res := proto.CaptureResult{Reason: proto.CaptureStopped, Peak: -120}
	select { // it is starting: 200-400 ms
	case <-ready:
	case <-tap.stop:
		return res, nil
	case <-ctx.Done():
		return proto.CaptureResult{}, ctx.Err()
	}
	t.mu.Lock()
	if t.started == nil || p.SampleRate != 0 && p.SampleRate != t.started.SampleRate {
		t.mu.Unlock()
		drop() // it did not start, or not at this rate: Stop goes to the microphone
		select {
		case <-tap.stop:
			return res, nil
		default:
		}
		return t.Audio.Record(ctx, id, p, fn)
	}
	started := *t.started
	t.mu.Unlock()

	begin := time.Now()
	started.Job, started.StartMS = id, 0
	if len(p.Devices) > 0 && p.Devices[0] != started.Device {
		started.FellBack, started.FallbackReason = true, "a meeting records, so the dictation hears its input"
	}
	fn(AudioEvent{Started: &started})
	res.Device = started.Device
	limit := int(p.MaxSeconds * float64(started.SampleRate))
	hand := func() bool { // false: MaxSeconds of audio went by
		for _, ev := range tap.take() {
			switch {
			case ev.PCM != nil:
				pcm := *ev.PCM
				if started.SampleRate == asr.SampleRate {
					t.playback.suppress(ctx, tap, &pcm)
				}
				pcm.Job, pcm.Seq, pcm.Offset = id, res.Frames, res.Samples
				if res.Frames == 0 {
					res.FirstFrameMS = float64(time.Since(begin).Microseconds()) / 1000
				}
				res.Frames++
				res.Samples += len(pcm.Data) / 2
				fn(AudioEvent{PCM: &pcm})
			case ev.Level != nil:
				level := *ev.Level
				level.Job, level.Seconds = id, float64(res.Samples)/float64(started.SampleRate)
				res.Peak = max(res.Peak, level.Peak)
				fn(AudioEvent{Level: &level})
			case ev.Restarted != nil:
				restarted := *ev.Restarted
				restarted.Job = id
				res.Restarts++
				res.Device = restarted.Device
				fn(AudioEvent{Restarted: &restarted})
			}
			if limit > 0 && res.Samples >= limit {
				res.Reason = proto.CaptureMaxSeconds
				return false
			}
		}
		return true
	}
	var err error
	for more := true; more; {
		select {
		case <-ctx.Done():
			return proto.CaptureResult{}, ctx.Err()
		case <-tap.wake:
			more = hand()
		case <-tap.stop:
			// capture.stop sends the frame it was filling; here that frame is
			// the recording's next one, which holds the last words.
			hand()
			for frames, tail := res.Frames, time.After(micTapTail); res.Frames == frames && more; {
				select {
				case <-tap.wake:
					hand()
				case <-tap.ended:
					hand()
					more = false
				case <-ctx.Done():
					return proto.CaptureResult{}, ctx.Err()
				case <-tail:
					more = false
				}
			}
			more = false
		case <-tap.ended: // the meeting ended first: what was heard is the recording
			hand()
			more = false
			if tap.reason != "" {
				res.Reason = tap.reason
			}
			err = tap.err
		}
	}
	res.Seconds = float64(res.Samples) / float64(started.SampleRate)
	return res, err
}

// micTapTail is how long a stopped listener waits for the frame that was
// being filled: frames are 100 ms.
const micTapTail = 250 * time.Millisecond

func (l micListener) Stop(ctx context.Context, id string) error {
	l.t.mu.Lock()
	tap := l.t.taps[id]
	l.t.mu.Unlock()
	if tap == nil {
		return l.t.Audio.Stop(ctx, id)
	}
	tap.stopMu.Do(func() { close(tap.stop) })
	return nil
}

func (tap *micTap) push(ev AudioEvent) {
	if ev.PCM != nil { // the listener's own bytes: the recording's go on to its recognizer
		pcm := *ev.PCM
		pcm.Data = slices.Clone(pcm.Data)
		ev.PCM = &pcm
	}
	tap.mu.Lock()
	tap.queue = append(tap.queue, ev)
	tap.mu.Unlock()
	select {
	case tap.wake <- struct{}{}:
	default:
	}
}

func (tap *micTap) take() []AudioEvent {
	tap.mu.Lock()
	defer tap.mu.Unlock()
	queue := tap.queue
	tap.queue = nil
	return queue
}

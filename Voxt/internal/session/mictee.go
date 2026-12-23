package session

import (
	"context"
	"slices"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// MicTee is the microphone of a recording that runs for long (a
// meeting's), which others can hear while it does: the helper records one
// capture.start at a time, so a dictation begun during a meeting got
// "busy". Record is the long recording's; Listener is the Audio of the
// others.
type MicTee struct {
	Audio Audio // the microphone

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
	stopMu sync.Once
}

func (t *MicTee) Record(ctx context.Context, id string, p proto.CaptureParams, fn func(AudioEvent)) (proto.CaptureResult, error) {
	ready := make(chan struct{})
	var once sync.Once
	t.mu.Lock()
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
	if ready := t.ready; ready != nil && t.started == nil { // it is starting: 200-400 ms
		t.mu.Unlock()
		select {
		case <-ready:
		case <-ctx.Done():
			return proto.CaptureResult{}, ctx.Err()
		}
		t.mu.Lock()
	}
	if t.started == nil || p.SampleRate != 0 && p.SampleRate != t.started.SampleRate {
		t.mu.Unlock()
		return t.Audio.Record(ctx, id, p, fn)
	}
	started := *t.started
	tap := &micTap{wake: make(chan struct{}, 1), stop: make(chan struct{}), ended: make(chan struct{})}
	if t.taps == nil {
		t.taps = map[string]*micTap{}
	}
	t.taps[id] = tap
	t.mu.Unlock()
	defer func() {
		t.mu.Lock()
		if t.taps[id] == tap {
			delete(t.taps, id)
		}
		t.mu.Unlock()
	}()

	begin := time.Now()
	started.Job, started.StartMS = id, 0
	fn(AudioEvent{Started: &started})
	res := proto.CaptureResult{Device: started.Device, Reason: proto.CaptureStopped, Peak: -120}
	limit := int(p.MaxSeconds * float64(started.SampleRate))
	hand := func() bool { // false: MaxSeconds of audio went by
		for _, ev := range tap.take() {
			switch {
			case ev.PCM != nil:
				pcm := *ev.PCM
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
	for more := true; more; {
		select {
		case <-ctx.Done():
			return proto.CaptureResult{}, ctx.Err()
		case <-tap.wake:
			more = hand()
		case <-tap.stop:
			hand()
			more = false
		case <-tap.ended: // the meeting ended first: what was heard is the recording
			hand()
			more = false
		}
	}
	res.Seconds = float64(res.Samples) / float64(started.SampleRate)
	return res, nil
}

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

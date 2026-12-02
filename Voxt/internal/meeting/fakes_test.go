package meeting_test

import (
	"context"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

type fakeClock struct {
	mu sync.Mutex
	t  time.Time
}

func newFakeClock(start time.Time) *fakeClock {
	return &fakeClock{t: start}
}

func (c *fakeClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}

func (c *fakeClock) Advance(d time.Duration) {
	c.mu.Lock()
	c.t = c.t.Add(d)
	c.mu.Unlock()
}

type fakeAudio struct {
	startErr   error
	pcm        []byte
	levels     []float64 // dBFS levels sent after the audio
	levelsSent chan struct{}
	mu         sync.Mutex
	stops      map[string]chan struct{}
	jobs       []string
	// onStop runs once, at the next Stop, before the capture stops: a
	// test acts on the meeting while the manager waits for it.
	onStop func()
	// beforeLevel runs before each of levels is sent.
	beforeLevel func()
	// hostMS is the capture time of each Record's audio, in turn (0 past
	// the end: no time).
	hostMS []float64
	// raw goes out as PCMParams.Raw when a Record asks for it (EchoRaw).
	raw    []byte
	params []proto.CaptureParams
}

func newFakeAudio(pcm []byte) *fakeAudio {
	return &fakeAudio{pcm: pcm, stops: map[string]chan struct{}{}}
}

// running is how many captures are open: started and not stopped.
func (f *fakeAudio) running() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.stops)
}

func (f *fakeAudio) jobIDs() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := make([]string, len(f.jobs))
	copy(out, f.jobs)
	return out
}

func (f *fakeAudio) Record(ctx context.Context, id string, params proto.CaptureParams, fn func(session.AudioEvent)) (proto.CaptureResult, error) {
	if f.startErr != nil {
		return proto.CaptureResult{}, f.startErr
	}
	stop := make(chan struct{})
	f.mu.Lock()
	f.stops[id] = stop
	f.jobs = append(f.jobs, id)
	f.params = append(f.params, params)
	var hostMS float64
	if n := len(f.jobs) - 1; n < len(f.hostMS) {
		hostMS = f.hostMS[n]
	}
	f.mu.Unlock()
	fn(session.AudioEvent{Started: &proto.CaptureStartedParams{Job: id, SampleRate: asr.SampleRate}})
	chunk := f.pcm
	if len(chunk) == 0 {
		chunk = make([]byte, asr.BytesPerSecond/10)
	}
	var raw []byte
	if params.EchoRaw {
		raw = f.raw
	}
	fn(session.AudioEvent{PCM: &proto.PCMParams{Job: id, Data: chunk, HostMS: hostMS, Raw: raw}})
	for _, db := range f.levels {
		if f.beforeLevel != nil {
			f.beforeLevel()
		}
		fn(session.AudioEvent{Level: &proto.LevelParams{Job: id, RMS: db}})
	}
	if f.levelsSent != nil {
		close(f.levelsSent)
	}
	select {
	case <-ctx.Done():
		return proto.CaptureResult{}, ctx.Err()
	case <-stop:
		return proto.CaptureResult{Reason: proto.CaptureStopped}, nil
	}
}

func (f *fakeAudio) Stop(ctx context.Context, id string) error {
	f.mu.Lock()
	hook := f.onStop
	f.onStop = nil
	f.mu.Unlock()
	if hook != nil {
		hook()
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if ch, ok := f.stops[id]; ok {
		close(ch)
		delete(f.stops, id)
	}
	return nil
}

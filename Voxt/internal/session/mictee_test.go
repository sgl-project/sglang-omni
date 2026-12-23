package session

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// teeMic is a helper that records one capture.start at a time: Record
// answers "busy" while another runs.
type teeMic struct {
	mu      sync.Mutex
	fn      func(AudioEvent)
	stop    chan struct{}
	started []string
	began   chan string // each recording the helper started
}

func (m *teeMic) Record(ctx context.Context, id string, p proto.CaptureParams, fn func(AudioEvent)) (proto.CaptureResult, error) {
	m.mu.Lock()
	if m.fn != nil {
		m.mu.Unlock()
		return proto.CaptureResult{}, proto.Errorf(proto.CodeBusy, "A recording is running already")
	}
	stop := make(chan struct{})
	m.fn, m.stop, m.started = fn, stop, append(m.started, id)
	m.mu.Unlock()
	m.began <- id
	fn(AudioEvent{Started: &proto.CaptureStartedParams{Job: id, Device: "mic", SampleRate: 16000, StartMS: 300}})
	<-stop
	m.mu.Lock()
	m.fn = nil
	m.mu.Unlock()
	return proto.CaptureResult{Reason: proto.CaptureStopped}, nil
}

func (m *teeMic) Stop(context.Context, string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	close(m.stop)
	return nil
}

func (m *teeMic) emit(ev AudioEvent) {
	m.mu.Lock()
	fn := m.fn
	m.mu.Unlock()
	fn(ev)
}

// A recording begun while the meeting's runs hears the meeting's
// microphone, numbered from its own start, and ends without ending the
// meeting's; with no meeting it records the microphone itself.
func TestMicTeeListener(t *testing.T) {
	mic := &teeMic{began: make(chan string, 4)}
	tee := &MicTee{Audio: mic}
	ctx := context.Background()
	meeting := make(chan AudioEvent, 16)
	meetingDone := make(chan struct{})
	go func() {
		defer close(meetingDone)
		tee.Record(ctx, "meeting", proto.CaptureParams{}, func(ev AudioEvent) { meeting <- ev })
	}()
	if ev := <-meeting; ev.Started == nil {
		t.Fatalf("the meeting's first event: %+v", ev)
	}
	mic.emit(AudioEvent{PCM: &proto.PCMParams{Job: "meeting", Seq: 0, Data: make([]byte, 3200)}}) // before the dictation: not its audio

	heard := make(chan AudioEvent, 16)
	type end struct {
		res proto.CaptureResult
		err error
	}
	ended := make(chan end, 1)
	go func() {
		res, err := tee.Listener().Record(ctx, "dictation", proto.CaptureParams{SampleRate: 16000}, func(ev AudioEvent) { heard <- ev })
		ended <- end{res, err}
	}()
	next := func() AudioEvent {
		t.Helper()
		select {
		case ev := <-heard:
			return ev
		case e := <-ended:
			t.Fatalf("the dictation ended early: %+v, %v", e.res, e.err)
		case <-time.After(5 * time.Second):
			t.Fatal("the dictation heard nothing")
		}
		return AudioEvent{}
	}
	if ev := next(); ev.Started == nil || ev.Started.Job != "dictation" || ev.Started.Device != "mic" || ev.Started.SampleRate != 16000 {
		t.Fatalf("the dictation's start: %+v", ev.Started)
	}
	frame := make([]byte, 3200)
	frame[0] = 7
	mic.emit(AudioEvent{PCM: &proto.PCMParams{Job: "meeting", Seq: 1, Offset: 1600, Data: frame}})
	mic.emit(AudioEvent{Level: &proto.LevelParams{Job: "meeting", Seconds: 0.2, Peak: -6}})
	mic.emit(AudioEvent{PCM: &proto.PCMParams{Job: "meeting", Seq: 2, Offset: 3200, Data: frame}})
	if ev := next(); ev.PCM == nil || ev.PCM.Job != "dictation" || ev.PCM.Seq != 0 || ev.PCM.Offset != 0 || ev.PCM.Data[0] != 7 {
		t.Fatalf("the dictation's first audio: %+v", ev.PCM)
	}
	if ev := next(); ev.Level == nil || ev.Level.Job != "dictation" || ev.Level.Seconds != 0.1 {
		t.Fatalf("the dictation's level: %+v", ev.Level)
	}
	if ev := next(); ev.PCM == nil || ev.PCM.Seq != 1 || ev.PCM.Offset != 1600 {
		t.Fatalf("the dictation's second audio: %+v", ev.PCM)
	}
	if err := tee.Listener().Stop(ctx, "dictation"); err != nil {
		t.Fatal(err)
	}
	e := <-ended
	if e.err != nil || e.res.Frames != 2 || e.res.Samples != 3200 || e.res.Seconds != 0.2 || e.res.Reason != proto.CaptureStopped || e.res.Peak != -6 || e.res.Device != "mic" {
		t.Fatalf("the dictation's recording: %+v, %v", e.res, e.err)
	}
	select {
	case <-meetingDone:
		t.Fatal("the dictation's end ended the meeting's recording")
	default:
	}
	if len(mic.started) != 1 {
		t.Fatalf("the helper was asked for %v", mic.started)
	}

	// MaxSeconds of audio ends a listener by itself.
	go func() {
		res, err := tee.Listener().Record(ctx, "short", proto.CaptureParams{MaxSeconds: 0.1}, func(AudioEvent) {})
		ended <- end{res, err}
	}()
	for done := false; !done; {
		select {
		case e = <-ended:
			done = true
		case <-time.After(5 * time.Millisecond):
			mic.emit(AudioEvent{PCM: &proto.PCMParams{Job: "meeting", Data: frame}})
		}
	}
	if e.err != nil || e.res.Reason != proto.CaptureMaxSeconds || e.res.Samples != 1600 {
		t.Fatalf("the short recording: %+v, %v", e.res, e.err)
	}

	// The meeting over, a dictation records the microphone itself.
	tee.Stop(ctx, "meeting")
	<-meetingDone
	go func() {
		res, err := tee.Listener().Record(ctx, "alone", proto.CaptureParams{}, func(AudioEvent) {})
		ended <- end{res, err}
	}()
	for id := range mic.began {
		if id == "alone" {
			break
		}
	}
	tee.Listener().Stop(ctx, "alone")
	if e := <-ended; e.err != nil {
		t.Fatal(e.err)
	}
}

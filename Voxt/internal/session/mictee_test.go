package session

import (
	"context"
	"errors"
	"runtime"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// teeMic is a helper that records one capture.start at a time: Record
// answers "busy" while another runs.
type teeMic struct {
	hold    chan struct{} // non-nil: the recording starts when it closes
	fail    error         // what the recording ends with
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
	if m.hold != nil {
		<-m.hold
	}
	fn(AudioEvent{Started: &proto.CaptureStartedParams{Job: id, Device: "mic", SampleRate: 16000, StartMS: 300}})
	<-stop
	m.mu.Lock()
	m.fn = nil
	m.mu.Unlock()
	if m.fail != nil {
		return proto.CaptureResult{}, m.fail
	}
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
	if _, err := tee.Record(ctx, "reconnect", proto.CaptureParams{}, func(AudioEvent) {}); err == nil {
		t.Fatal("a second microphone owner was accepted")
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
	mic.emit(AudioEvent{PCM: &proto.PCMParams{Job: "meeting", Seq: 3, Offset: 4800, Data: frame}}) // the frame being filled at the stop
	if ev := next(); ev.PCM == nil || ev.PCM.Seq != 2 {
		t.Fatalf("the audio after the stop: %+v", ev.PCM)
	}
	e := <-ended
	if e.err != nil || e.res.Frames != 3 || e.res.Samples != 4800 || e.res.Seconds != 0.3 || e.res.Reason != proto.CaptureStopped || e.res.Peak != -6 || e.res.Device != "mic" {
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

// A Stop while the meeting's microphone still starts ends the listener;
// a meeting whose recording fails ends it with that error; and a listener
// asked for another input says that it fell back.
func TestMicTeeListenerEdges(t *testing.T) {
	ctx := context.Background()
	type end struct {
		res proto.CaptureResult
		err error
	}
	mic := &teeMic{began: make(chan string, 4), hold: make(chan struct{})}
	tee := &MicTee{Audio: mic}
	meetingDone := make(chan struct{})
	go func() {
		defer close(meetingDone)
		tee.Record(ctx, "meeting", proto.CaptureParams{}, func(AudioEvent) {})
	}()
	<-mic.began // the meeting's capture.start is out; nothing started yet
	ended := make(chan end, 1)
	listening := make(chan struct{})
	go func() {
		close(listening)
		res, err := tee.Listener().Record(ctx, "early", proto.CaptureParams{}, func(AudioEvent) { t.Error("an event for a listener stopped before the start") })
		ended <- end{res, err}
	}()
	<-listening
	for stopped := false; !stopped; { // until the listener's tap is there to stop
		tee.mu.Lock()
		_, stopped = tee.taps["early"]
		tee.mu.Unlock()
		runtime.Gosched()
	}
	tee.Listener().Stop(ctx, "early")
	if e := <-ended; e.err != nil || e.res.Frames != 0 || e.res.Reason != proto.CaptureStopped {
		t.Fatalf("stopped while the meeting started: %+v, %v", e.res, e.err)
	}
	if len(mic.started) != 1 {
		t.Fatalf("the helper was asked for %v", mic.started)
	}

	close(mic.hold)
	heard := make(chan AudioEvent, 4)
	go func() {
		res, err := tee.Listener().Record(ctx, "late", proto.CaptureParams{Devices: []string{"headset"}}, func(ev AudioEvent) { heard <- ev })
		ended <- end{res, err}
	}()
	if ev := <-heard; ev.Started == nil || !ev.Started.FellBack || ev.Started.FallbackReason == "" || ev.Started.Device != "mic" {
		t.Fatalf("the start of a listener that asked for another input: %+v", ev.Started)
	}
	mic.fail = proto.Errorf(proto.CodeDeviceUnavailable, "No input gave audio")
	tee.Stop(ctx, "meeting")
	<-meetingDone
	var pe *proto.Error
	if e := <-ended; !errors.As(e.err, &pe) || pe.Code != proto.CodeDeviceUnavailable {
		t.Fatalf("the meeting's recording failed, the listener's ended with %+v, %v", e.res, e.err)
	}
}

func TestBusyMicrophoneIsNotSilence(t *testing.T) {
	if p := ProblemOf(proto.Errorf(proto.CodeBusy, "already recording")); p.Code != ProblemMicBusy {
		t.Fatal(p)
	}
}

package meeting_test

import (
	"context"
	"errors"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// droppingAudio loses its first capture on its own, the way a
// microphone unplugged or lost on wake from sleep does.
type droppingAudio struct {
	*fakeAudio
	dropped     chan struct{}
	reconnected chan struct{}
}

func (a *droppingAudio) Record(ctx context.Context, id string, params proto.CaptureParams, fn func(session.AudioEvent)) (proto.CaptureResult, error) {
	if len(a.jobIDs()) > 0 {
		if len(a.jobIDs()) == 1 {
			close(a.reconnected)
		}
		return a.fakeAudio.Record(ctx, id, params, fn)
	}
	a.fakeAudio.mu.Lock()
	a.fakeAudio.jobs = append(a.fakeAudio.jobs, id)
	a.fakeAudio.mu.Unlock()
	fn(session.AudioEvent{Started: &proto.CaptureStartedParams{Job: id, SampleRate: asr.SampleRate}})
	fn(session.AudioEvent{PCM: &proto.PCMParams{Job: id, Data: []byte{9}}})
	<-a.dropped
	return proto.CaptureResult{}, errors.New("device lost")
}

// A microphone lost while its streaming ASR connection hangs still
// reconnects: the hung Final must not leave the meeting recording nothing.
func TestLostMicReconnectsWhileFinalHangs(t *testing.T) {
	t.Cleanup(meeting.SetLostFinalWaitForTest(50 * time.Millisecond))
	mic := &droppingAudio{fakeAudio: newFakeAudio([]byte{9}), dropped: make(chan struct{}), reconnected: make(chan struct{})}
	streamer := newFinishGateStreamer() // the first stream's Final never returns until cleanup
	m, ctx := testManagerStreams(t, mic, newFakeAudio([]byte{8}), streamer, &meetTestStreamer{})
	t.Cleanup(streamer.release)
	id, err := m.Start(ctx, meeting.StartRequest{Mode: meeting.ModeRecording})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Finish(ctx, id)
	close(mic.dropped)
	select {
	case <-streamer.finishStarted:
	case <-time.After(2 * time.Second):
		t.Fatal("the lost track did not reach its Final")
	}
	select {
	case <-mic.reconnected:
	case <-time.After(3 * time.Second):
		t.Fatal("the lost microphone did not reconnect behind its hung Final")
	}
}

// lostAudio is system audio given up for good: its first capture ends once
// dropped, and every reopen fails.
type lostAudio struct {
	*fakeAudio
	dropped chan struct{}
}

func (a *lostAudio) Record(ctx context.Context, id string, _ proto.CaptureParams, fn func(session.AudioEvent)) (proto.CaptureResult, error) {
	select {
	case <-a.dropped:
		return proto.CaptureResult{}, errors.New("system audio unavailable")
	default:
	}
	a.fakeAudio.mu.Lock()
	a.fakeAudio.jobs = append(a.fakeAudio.jobs, id)
	a.fakeAudio.mu.Unlock()
	fn(session.AudioEvent{Started: &proto.CaptureStartedParams{Job: id, SampleRate: asr.SampleRate}})
	select {
	case <-a.dropped:
	case <-ctx.Done():
	}
	return proto.CaptureResult{}, errors.New("device lost")
}

// TestLostSystemAudioKeepsTheMergedStream: when a Power-saving meeting
// gives system audio up, its merged stream goes on with the microphone alone,
// told so, with no new stream and no microphone restart.
func TestLostSystemAudioKeepsTheMergedStream(t *testing.T) {
	t.Cleanup(meeting.SetReconnectDelaysForTest())
	t.Cleanup(meeting.SetLostFinalWaitForTest(50 * time.Millisecond))
	ctx := context.Background()
	r := newCaptureRig(t)
	sys := &lostAudio{fakeAudio: newFakeAudio(nil), dropped: make(chan struct{})}
	mono, stereo := &countingStreamer{}, &channelStreamer{}
	r.m = meeting.NewManager(meeting.Config{
		Mic: r.mic, System: sys, Store: r.meetings, Dir: r.dir,
		Now:       newFakeClock(time.Unix(1_700_000_000, 0)).Now,
		Privacy:   func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
		Settings:  func() settings.Meeting { return settings.Meeting{NoFinalPass: true, NoAutoSummary: true} },
		FreeSpace: func(string) (int64, error) { return meeting.DiskMinStartBytes() + 1, nil },
		ASR: func(context.Context, meeting.Source) (meeting.TrackASR, error) {
			return meeting.TrackASR{Caps: asr.Caps{Stream: true}, Streamer: mono, Stereo: stereo}, nil
		},
	})
	id, err := r.m.Start(ctx, meeting.StartRequest{Mode: meeting.ModeMeeting})
	if err != nil {
		t.Fatal(err)
	}
	defer r.m.Finish(ctx, id)
	degraded := make(chan struct{})
	var once sync.Once
	defer r.m.Subscribe(func(s meeting.Snapshot) {
		if s.Mode == meeting.ModeRecording {
			once.Do(func() { close(degraded) })
		}
	})()
	close(sys.dropped)
	select {
	case <-degraded:
	case <-time.After(3 * time.Second):
		t.Fatal("system audio was not given up")
	}
	if got := r.m.Current(); got.State != meeting.StateRecording || mono.opens.Load() != 0 || stereo.opens.Load() != 1 || stereo.finishes.Load() != 0 || len(r.mic.jobIDs()) != 1 || stereo.last() != "mic true, system false" {
		t.Fatalf("state %s, %d mono and %d stereo streams (%d ended), %d microphone captures, told %q; want recording, 0, 1 (0), 1, the microphone alone",
			got.State, mono.opens.Load(), stereo.opens.Load(), stereo.finishes.Load(), len(r.mic.jobIDs()), stereo.last())
	}
}

// TestReconnectedSystemAudioRejoinsTheMergedStream: while a Power-saving
// meeting's system audio reconnects, its merged stream goes on with the
// microphone alone, and takes the system audio back once it returns.
func TestReconnectedSystemAudioRejoinsTheMergedStream(t *testing.T) {
	t.Cleanup(meeting.SetLostFinalWaitForTest(50 * time.Millisecond))
	ctx := context.Background()
	r := newCaptureRig(t)
	sys := &droppingAudio{fakeAudio: newFakeAudio(nil), dropped: make(chan struct{}), reconnected: make(chan struct{})}
	stereo := &channelStreamer{}
	r.m = meeting.NewManager(meeting.Config{
		Mic: r.mic, System: sys, Store: r.meetings, Dir: r.dir,
		Now:       newFakeClock(time.Unix(1_700_000_000, 0)).Now,
		Privacy:   func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
		Settings:  func() settings.Meeting { return settings.Meeting{NoFinalPass: true, NoAutoSummary: true} },
		FreeSpace: func(string) (int64, error) { return meeting.DiskMinStartBytes() + 1, nil },
		ASR: func(context.Context, meeting.Source) (meeting.TrackASR, error) {
			return meeting.TrackASR{Caps: asr.Caps{Stream: true}, Streamer: &countingStreamer{}, Stereo: stereo}, nil
		},
	})
	id, err := r.m.Start(ctx, meeting.StartRequest{Mode: meeting.ModeMeeting})
	if err != nil {
		t.Fatal(err)
	}
	close(sys.dropped)
	select {
	case <-sys.reconnected:
	case <-time.After(3 * time.Second):
		t.Fatal("system audio did not reconnect")
	}
	if err := r.m.Finish(ctx, id); err != nil { // its audio has reached the mixer
		t.Fatal(err)
	}
	stereo.mu.Lock()
	told := strings.Join(stereo.told, "; ")
	stereo.mu.Unlock()
	if want := "mic true, system true; mic true, system false; mic true, system true"; told != want || stereo.opens.Load() != 1 {
		t.Errorf("%d stereo streams, told %q; want 1, %q", stereo.opens.Load(), told, want)
	}
}

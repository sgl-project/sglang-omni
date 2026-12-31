package meeting_test

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type resumeGateAudio struct {
	*fakeAudio
	entered chan struct{}
	release chan struct{}
}

func (a *resumeGateAudio) Record(ctx context.Context, id string, p proto.CaptureParams, fn func(session.AudioEvent)) (proto.CaptureResult, error) {
	if a.entered != nil {
		close(a.entered)
		a.entered = nil
		<-a.release
	}
	return a.fakeAudio.Record(ctx, id, p, fn)
}

// TestSetModeRecoveryAfterVoiceMemo covers the three ways leaving a voice memo
// can fail or succeed: the ordinary switch, system audio refusing to open, and
// the caption model not being ready. A failure must leave the original capture
// alone and must not strand the meeting in the requested mode.
func TestSetModeRecoveryAfterVoiceMemo(t *testing.T) {
	for _, tc := range []struct {
		name        string
		target      meeting.Mode
		systemFails bool
		modelFails  bool
	}{
		{name: "system audio opens", target: meeting.ModeMeeting},
		{name: "system audio cannot open", target: meeting.ModeMeeting, systemFails: true},
		{name: "caption model is not ready", target: meeting.ModeCaptions, modelFails: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			r := newCaptureRig(t)
			r.m = meeting.NewManager(meeting.Config{
				Mic: r.mic, System: r.sys, Store: r.meetings, Dir: r.dir,
				Now:       newFakeClock(time.Unix(1_700_000_000, 0)).Now,
				Privacy:   func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
				FreeSpace: func(string) (int64, error) { return meeting.DiskMinStartBytes() + 1, nil },
				Settings:  func() settings.Meeting { return settings.Meeting{NoAutoSummary: true, NoFinalPass: true} },
				LLM: func(context.Context, string) (meeting.SummaryChat, error) {
					if tc.modelFails {
						return nil, errors.New("model is starting")
					}
					return &promptChat{}, nil
				},
			})
			id, err := r.m.Start(ctx, meeting.StartRequest{Mode: meeting.ModeRecording})
			if err != nil {
				t.Fatal(err)
			}
			if tc.systemFails {
				r.sys.startErr = errors.New("permission denied")
			}
			err = r.m.SetMode(ctx, id, tc.target)
			failed := tc.systemFails || tc.modelFails
			if failed == (err == nil) {
				t.Fatalf("SetMode error = %v, want failure %v", err, failed)
			}
			if tc.modelFails && !errors.Is(err, meeting.ErrCaptionModel) {
				t.Fatalf("SetMode error = %v, want ErrCaptionModel", err)
			}
			wantMode := tc.target
			if failed {
				wantMode = meeting.ModeRecording
			}
			got := r.m.Current()
			if got.Mode != wantMode || got.State != meeting.StateRecording {
				t.Fatalf("after SetMode: mode %s, state %s; want %s, recording", got.Mode, got.State, wantMode)
			}
			if r.mic.running() != 1 {
				t.Fatalf("microphone captures open = %d, want 1", r.mic.running())
			}
			wantSystem := 0
			if !failed {
				wantSystem = 1
			}
			if r.sys.running() != wantSystem {
				t.Fatalf("system captures open = %d, want %d", r.sys.running(), wantSystem)
			}
			if tc.systemFails {
				r.sys.startErr = nil
				if err := r.m.SetMode(ctx, id, tc.target); err != nil {
					t.Fatalf("retry SetMode: %v", err)
				}
				if got := r.m.Current(); got.Mode != tc.target || r.sys.running() != 1 {
					t.Fatalf("after retry: %+v, system captures %d", got, r.sys.running())
				}
			}
			// It ends, closing its recordings: Windows removes no open file.
			if err := r.m.Finish(ctx, id); err != nil {
				t.Fatal(err)
			}
		})
	}
}

// A mode change made while Resume opens its tracks is a recording change:
// Resume has claimed the meeting back from Pause, so the new mode's tracks
// must open instead of taking SetMode's paused path.
func TestSetModeDuringResumeStartsNewModeTracks(t *testing.T) {
	ctx := context.Background()
	r := newCaptureRig(t)
	mic := &resumeGateAudio{fakeAudio: newFakeAudio(nil)}
	m := meeting.NewManager(meeting.Config{
		Mic: mic, System: r.sys, Store: r.meetings, Dir: r.dir,
		Now:       newFakeClock(time.Unix(1_700_000_000, 0)).Now,
		Privacy:   func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
		FreeSpace: func(string) (int64, error) { return meeting.DiskMinStartBytes() + 1, nil },
		Settings:  func() settings.Meeting { return settings.Meeting{NoAutoSummary: true, NoFinalPass: true} },
	})
	t.Cleanup(func() {
		if mic.release != nil {
			select {
			case <-mic.release:
			default:
				close(mic.release)
			}
		}
		if cur := m.Current(); cur.ID != "" && cur.State.Active() {
			_ = m.Finish(context.Background(), cur.ID)
		}
	})
	id, err := m.Start(ctx, meeting.StartRequest{Mode: meeting.ModeRecording})
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Pause(ctx, id); err != nil {
		t.Fatal(err)
	}
	entered := make(chan struct{})
	mic.entered = entered
	mic.release = make(chan struct{})
	resumed := make(chan error, 1)
	go func() { resumed <- m.Resume(ctx, id) }()
	select {
	case <-entered:
	case <-time.After(3 * time.Second):
		t.Fatal("Resume did not open its microphone")
	}
	if err := m.SetMode(ctx, id, meeting.ModeMeeting); err != nil {
		t.Fatalf("SetMode while Resume opens the microphone: %v", err)
	}
	close(mic.release)
	select {
	case err = <-resumed:
	case <-time.After(3 * time.Second):
		t.Fatal("Resume did not finish")
	}
	if r.sys.running() != 1 {
		t.Fatalf("system captures open = %d, want 1 after SetMode during Resume", r.sys.running())
	}
	if got := m.Current(); got.Mode != meeting.ModeMeeting || got.State != meeting.StateRecording {
		t.Fatalf("after SetMode during Resume: mode %s, state %s; want meeting, recording", got.Mode, got.State)
	}
	if mic.running() != 1 {
		t.Fatalf("microphone captures open = %d, want 1", mic.running())
	}
	if err != nil {
		t.Fatalf("Resume after SetMode: %v", err)
	}
}

// TestFailedResumeStaysPaused: the timer and the card must not claim that a
// meeting is recording when Resume could not open its tracks. The original
// captures were stopped by Pause, so a failed Resume leaves none open and can
// be retried once the capture error is fixed.
func TestFailedResumeStaysPaused(t *testing.T) {
	ctx := context.Background()
	r := newCaptureRig(t)
	id, err := r.m.Start(ctx, meeting.StartRequest{Mode: meeting.ModeMeeting})
	if err != nil {
		t.Fatal(err)
	}
	if err := r.m.Pause(ctx, id); err != nil {
		t.Fatal(err)
	}
	r.sys.startErr = errors.New("permission denied")
	var se *meeting.StartError
	if err := r.m.Resume(ctx, id); !errors.As(err, &se) || se.Source != meeting.SourceSystem {
		t.Fatalf("Resume: %v, want system audio's start error", err)
	}
	if got := r.m.Current(); got.State != meeting.StatePaused || got.Mode != meeting.ModeMeeting {
		t.Fatalf("after a failed Resume: mode %s, state %s; want meeting, paused", got.Mode, got.State)
	}
	if r.mic.running() != 0 || r.sys.running() != 0 {
		t.Fatalf("after a failed Resume: %d microphone and %d system captures open, want none", r.mic.running(), r.sys.running())
	}
	r.sys.startErr = nil
	if err := r.m.Resume(ctx, id); err != nil {
		t.Fatalf("retry Resume: %v", err)
	}
	if got := r.m.Current(); got.State != meeting.StateRecording || r.mic.running() != 1 || r.sys.running() != 1 {
		t.Fatalf("after retry: state %s, %d microphone and %d system captures open", got.State, r.mic.running(), r.sys.running())
	}
}

// TestResumeRestartsEveryTrackTranscription checks both capture and live ASR,
// not just the timer: Resume must open a new stream for every source in the
// current mode and deliver its first live text without changing the mode.
func TestResumeRestartsEveryTrackTranscription(t *testing.T) {
	for _, mode := range []meeting.Mode{meeting.ModeRecording, meeting.ModeMeeting, meeting.ModeCaptions} {
		t.Run(string(mode), func(t *testing.T) {
			ctx := context.Background()
			r := newCaptureRig(t)
			r.mic.pcm, r.sys.pcm = liveTestPCM(t), liveTestPCM(t)
			micASR, systemASR := &countingStreamer{}, &countingStreamer{}
			r.m = meeting.NewManager(meeting.Config{
				Mic: r.mic, System: r.sys, Store: r.meetings, Dir: r.dir,
				Now:       newFakeClock(time.Unix(1_700_000_000, 0)).Now,
				Privacy:   func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
				FreeSpace: func(string) (int64, error) { return meeting.DiskMinStartBytes() + 1, nil },
				Settings:  func() settings.Meeting { return settings.Meeting{NoAutoSummary: true, NoFinalPass: true} },
				LLM:       func(context.Context, string) (meeting.SummaryChat, error) { return &promptChat{}, nil },
				ASR: func(_ context.Context, src meeting.Source) (meeting.TrackASR, error) {
					streamer := micASR
					text := "microphone words"
					if src == meeting.SourceSystem {
						streamer, text = systemASR, "system words"
					}
					streamer.meetTestStreamer.text = text
					return meeting.TrackASR{Caps: streamer.Caps(), Streamer: streamer}, nil
				},
			})
			updates := make(chan meeting.Snapshot, 64)
			cancel := r.m.Subscribe(func(s meeting.Snapshot) {
				select {
				case updates <- s:
				default:
				}
			})
			defer cancel()
			id, err := r.m.Start(ctx, meeting.StartRequest{Mode: mode})
			if err != nil {
				t.Fatal(err)
			}
			sources := mode.Sources()
			waitLive := func() {
				t.Helper()
				deadline := time.NewTimer(3 * time.Second)
				defer deadline.Stop()
				for {
					s := r.m.Current()
					ready := true
					for _, src := range sources {
						ready = ready && s.Live[src] != ""
					}
					if ready {
						return
					}
					select {
					case <-updates:
					case <-deadline.C:
						t.Fatalf("no live text on every track: %+v", s.Live)
					}
				}
			}
			waitLive()
			beforeMic, beforeSystem := int(micASR.opens.Load()), int(systemASR.opens.Load())
			if err := r.m.Pause(ctx, id); err != nil {
				t.Fatal(err)
			}
			if r.mic.running() != 0 || r.sys.running() != 0 {
				t.Fatalf("paused with captures open: mic %d, system %d", r.mic.running(), r.sys.running())
			}
			if err := r.m.Resume(ctx, id); err != nil {
				t.Fatalf("Resume: %v", err)
			}
			afterMic, afterSystem := int(micASR.opens.Load()), int(systemASR.opens.Load())
			wantSystem := 0
			if mode != meeting.ModeRecording {
				wantSystem = 1
			}
			if afterMic-beforeMic != 1 || afterSystem-beforeSystem != wantSystem {
				t.Fatalf("Resume opened mic %d and system %d streams; want 1 and %d", afterMic-beforeMic, afterSystem-beforeSystem, wantSystem)
			}
			waitLive()
			if got := r.m.Current(); got.Mode != mode || got.State != meeting.StateRecording {
				t.Fatalf("after Resume: mode %s, state %s", got.Mode, got.State)
			}
			// It ends, closing its recordings: Windows removes no open file.
			if err := r.m.Finish(ctx, id); err != nil {
				t.Fatal(err)
			}
		})
	}
}

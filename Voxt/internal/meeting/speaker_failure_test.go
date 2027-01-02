package meeting

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/speaker"
)

type failingVoiceModel struct {
	stage  string
	opened int
}

func (f *failingVoiceModel) Open(context.Context) (speaker.Stream, error) {
	f.opened++
	if f.stage == "open" {
		return nil, errors.New("model failed to load")
	}
	if f.stage == "cancel" {
		return nil, context.Canceled
	}
	return f, nil
}

func (*failingVoiceModel) Push(context.Context, []byte) ([]speaker.Frame, error) {
	return nil, errors.New("classifier exited")
}

func (*failingVoiceModel) Close() error { return nil }

func TestFailedSpeakerRunDoesNotRestartOrLoseConfirmedNames(t *testing.T) {
	for _, stage := range []string{"missing", "open", "cancel", "push"} {
		t.Run(stage, func(t *testing.T) {
			ctx := context.Background()
			m, _, _ := liveFixture(t, settings.MeetingTuning{})
			m.cfg.Dir = t.TempDir()
			m.cfg.SystemCaptureOK = func() bool { return true }
			model := &failingVoiceModel{stage: stage}
			m.cfg.SpeakerModel = model
			m.cfg.SpeakerReady = func() bool { return stage != "missing" }
			enabled := true
			m.cfg.Settings = func() settings.Meeting { return settings.Meeting{LiveSpeakers: enabled} }
			capture := func() {
				m.cfg.System = &speakerTestCapture{stopped: make(chan struct{})}
				m.cfg.Mic = &speakerTestCapture{stopped: make(chan struct{})}
			}
			start := func() string {
				capture()
				id, err := m.Start(ctx, StartRequest{Mode: ModeMeeting})
				if err != nil {
					t.Fatal(err)
				}
				return id
			}
			id := start()
			run := m.voice
			if stage == "push" {
				m.mu.Lock()
				m.snap.Speakers = map[string]string{"s1": "Pat"}
				m.snap.Segments = []Segment{{Speaker: "s1"}, {Speaker: "~2"}}
				m.snap.LiveSpeakers = map[Source]string{SourceSystem: "~2"}
				m.mu.Unlock()
				run.offer(0, make([]byte, 6400))
			}
			if run != nil {
				select {
				case <-run.done:
				case <-time.After(2 * time.Second):
					t.Fatal("classifier did not stop")
				}
			}
			check := func() {
				t.Helper()
				s := m.Current()
				wantProblem := ProblemKeySpeakerStopped
				if stage == "missing" {
					wantProblem = ProblemKeySpeakerMissing
				}
				if s.State != StateRecording || !s.SpeakerFailed || s.Problem == nil || s.Problem.Key != wantProblem || m.tracks[SourceSystem].voice.Load() != nil || len(s.LiveSpeakers) != 0 {
					t.Fatalf("expected recording without a classifier, got %+v, problem %+v", s, s.Problem)
				}
				if stage == "push" && (s.Speakers["s1"] != "Pat" || s.Segments[0].Speaker != "s1" || s.Segments[1].Speaker != "") {
					t.Fatalf("wrong labels after failure: %+v", s)
				}
			}
			check()
			m.noteBacklog(2 * time.Minute)
			if p := m.Current().Problem; p == nil || p.Key != ProblemKeyLiveBacklog {
				t.Fatalf("speaker failure hid backlog: %+v", p)
			}
			m.noteBacklog(0)
			check()
			enabled = false
			m.RefreshLiveSpeakers()
			if m.Current().Problem != nil {
				t.Fatal("warning stayed visible with labels disabled")
			}
			enabled = true
			m.RefreshLiveSpeakers()
			check()
			if err := m.Pause(ctx, id); err != nil {
				t.Fatal(err)
			}
			capture()
			if err := m.Resume(ctx, id); err != nil {
				t.Fatal(err)
			}
			check()
			if stage == "missing" && model.opened != 0 || model.opened > 1 {
				t.Fatalf("unexpected classifier opens: %d", model.opened)
			}
			if err := m.Discard(ctx, id); err != nil {
				t.Fatal(err)
			}
			m.cfg.SpeakerReady = func() bool { return true }
			ready := make(chan struct{})
			close(ready)
			m.cfg.SpeakerModel = &voiceTestModel{ready: ready}
			m.cfg.Warn = func(msg string) { t.Errorf("unexpected warning on clean recording: %s", msg) }
			next := start()
			defer m.Discard(ctx, next)
			if s := m.Current(); s.SpeakerFailed || s.Problem != nil || m.tracks[SourceSystem].voice.Load() == nil {
				t.Fatalf("failure leaked into next recording: %+v", s)
			}
		})
	}
}

func TestExportStripsOnlyTentativeSpeaker(t *testing.T) {
	input := []Segment{{Start: time.Second, Speaker: "~1", Text: "Yes", Translation: "是"}, {Speaker: "s2"}, {Speaker: "me"}}
	got := SegmentsForExport(input)
	if got[0] != (ExportSegment{Start: time.Second, Text: "Yes", Translation: "是"}) || got[1].Speaker != "s2" || got[2].Speaker != "me" || input[0].Speaker != "~1" {
		t.Fatalf("export changed the caption or published a preview: %+v", got)
	}
}

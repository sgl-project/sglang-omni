package main

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/speaker"
)

func TestMeetingSpeakerUnavailableNotice(t *testing.T) {
	for _, test := range []struct {
		name       string
		status     models.Status
		want       []string
		action     string
		actionKind string
	}{
		{
			name:   "not installed",
			status: models.Status{},
			want:   []string{"Nemotron 3 Diarization (fp16)", "not installed", "Recording and transcription continue"},
			action: "Download speaker model", actionKind: "download",
		},
		{
			name:   "still downloading",
			status: models.Status{Downloading: true, Done: 42, Total: 100},
			want:   []string{"Nemotron 3 Diarization (fp16)", "downloading", "42%", "Recording and transcription continue"},
			action: "Download speaker model", actionKind: "download",
		},
		{
			name:   "download failed",
			status: models.Status{Err: errors.New("offline")},
			want:   []string{"Nemotron 3 Diarization (fp16)", "could not be downloaded", "Recording and transcription continue"},
			action: "Download speaker model", actionKind: "download",
		},
		{
			name:   "load or service failed",
			status: models.Status{Installed: true},
			want:   []string{"speaker model or service could not start", "Recording and transcription continue"},
			action: "Open Meeting settings", actionKind: "settings",
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			snapshot := meetingFixtureSnapshot()
			snapshot.SpeakerFailed = true
			snapshot.Problem = &meeting.Problem{Key: meeting.ProblemKeySpeakerStopped}
			state := buildMeetingOverlayViewState(i18n.NewTranslator("en"), snapshot, meetingCardInput{SpeakerModel: test.status})
			problem := state.Problem
			if problem == nil {
				t.Fatal("the speaker warning is absent from the meeting's main card")
			}
			for _, want := range test.want {
				if !strings.Contains(problem.Text, want) {
					t.Errorf("notice %q lacks %q", problem.Text, want)
				}
			}
			if problem.Action != test.action || problem.ActionKind != test.actionKind {
				t.Errorf("action = %q/%q, want %q/%q", problem.Action, problem.ActionKind, test.action, test.actionKind)
			}
			if state.Dot != meetingDotProblem {
				t.Errorf("dot = %q, want the high-severity problem dot", state.Dot)
			}
		})
	}
}

func TestMeetingSpeakerNoticeIsPersistentAndClearsAfterInstall(t *testing.T) {
	a := recordingCard(t, meeting.ModeMeeting)
	a.meetSnap.Problem = &meeting.Problem{Key: meeting.ProblemKeySpeakerStopped}
	a.modelStatus = map[string]models.Status{models.SpeakerDiarization: {}}
	tt, model := meetingCardTester(t, a, false)
	if model.NoticeH == 0 || !tt.HasText("Nemotron 3 Diarization (fp16)") {
		t.Fatal("the missing-speaker warning is not prominent on the main card")
	}
	for range 20 {
		frames(tt)
	}
	if !tt.HasText("Nemotron 3 Diarization (fp16)") {
		t.Fatal("the missing-speaker warning disappeared on its own")
	}
	a.modelStatus[models.SpeakerDiarization] = models.Status{Installed: true}
	tt, _ = meetingCardTester(t, a, false)
	if tt.HasText("Nemotron 3 Diarization (fp16)") || a.meetOvView.Problem != nil {
		t.Fatal("the warning stayed after the speaker model was installed")
	}
}

func TestMeetingSpeakerChineseNotice(t *testing.T) {
	snapshot := meetingFixtureSnapshot()
	snapshot.Problem = &meeting.Problem{Key: meeting.ProblemKeySpeakerStopped}
	state := buildMeetingOverlayViewState(i18n.NewTranslator("zh-Hans"), snapshot, meetingCardInput{SpeakerModel: models.Status{}})
	for _, want := range []string{"Nemotron 3 Diarization (fp16)", "未安装", "录音和转录会继续", "下载说话人模型"} {
		if state.Problem == nil || !strings.Contains(state.Problem.Text+state.Problem.Action, want) {
			t.Errorf("Chinese notice does not contain %q: %+v", want, state.Problem)
		}
	}
}

type speakerNoticeFileASR struct{}

func (speakerNoticeFileASR) Caps() asr.Caps { return asr.Caps{File: true} }
func (speakerNoticeFileASR) Transcribe(context.Context, asr.FileRequest) (asr.Result, error) {
	return asr.Result{}, nil
}

type speakerNoticeModel struct{}

func (speakerNoticeModel) Open(context.Context) (speaker.Stream, error) {
	return speakerNoticeStream{}, nil
}

type speakerNoticeStream struct{}

func (speakerNoticeStream) Push(context.Context, []byte) ([]speaker.Frame, error) { return nil, nil }
func (speakerNoticeStream) Close() error                                          { return nil }

func TestMeetingSpeakerStatusRefreshesActiveMeeting(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.prefs.Features.Meeting.LiveSpeakers = true
	a.modelStatus = map[string]models.Status{models.SpeakerDiarization: {}}
	a.meetMgr = meeting.NewManager(meeting.Config{
		Mic: &quietMic{}, System: &quietMic{}, Store: a.lib.store.Meetings(), Dir: t.TempDir(),
		SystemCaptureOK: func() bool { return true },
		Settings:        func() settings.Meeting { return settings.Meeting{LiveSpeakers: true} },
		SpeakerReady:    func() bool { return a.modelStatus[models.SpeakerDiarization].Installed },
		SpeakerModel:    speakerNoticeModel{},
		ASR: func(context.Context, meeting.Source) (meeting.TrackASR, error) {
			return meeting.TrackASR{Caps: asr.Caps{File: true}, File: speakerNoticeFileASR{}}, nil
		},
	})
	ctx := context.Background()
	id, err := a.meetMgr.Start(ctx, meeting.StartRequest{Mode: meeting.ModeMeeting})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = a.meetMgr.Discard(ctx, id) }()
	before := a.meetMgr.Current()
	if !before.SpeakerFailed || before.Problem == nil || before.Problem.Key != meeting.ProblemKeySpeakerStopped {
		t.Fatalf("missing model did not warn during recording: %+v", before)
	}

	a.modelStatus[models.SpeakerDiarization] = models.Status{Installed: true}
	a.meetingSpeakersInstalled(map[string]models.Status{})
	after := a.meetMgr.Current()
	if after.SpeakerFailed || after.Problem != nil {
		t.Fatalf("the active meeting was not refreshed after installation: %+v", after)
	}
}

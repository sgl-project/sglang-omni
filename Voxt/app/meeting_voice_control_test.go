package main

import (
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
)

func TestMeetingVoiceControl(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.meetMgr = nil // This test supplies the main-thread snapshots itself.
	oldReview, oldSend, oldShipped := reviewMeetingCommand, sendMeetingCommand, sgliveShipped
	t.Cleanup(func() { reviewMeetingCommand, sendMeetingCommand, sgliveShipped = oldReview, oldSend, oldShipped })
	sgliveShipped = func() bool { return true }
	a.prefs.Features.SGLive.On = true
	a.bar.process = &sglive.Run{}
	a.bar.view.Phase = sgliveOpen
	a.meetSnap = meeting.Snapshot{ID: "call", State: meeting.StateRecording, Mode: meeting.ModeMeeting, Elapsed: time.Second}
	a.toggleMeetingVoice()
	if a.meetingVoice != nil {
		t.Fatal("meeting experiment enabled by default")
	}
	a.prefs.Features.SGLive.MeetingVoice = true
	reviews, sends := 0, 0
	reviewMeetingCommand = func(options mygo.MessageOptions) (mygo.MessageResult, error) {
		reviews++
		if options.DefaultButton != 0 || !strings.HasSuffix(options.Detail, "打开字幕") {
			t.Fatal(options)
		}
		if reviews == 1 {
			return mygo.MessageResult{}, nil
		}
		if reviews == 3 {
			a.meetSnap.State = meeting.StatePaused
			a.syncMeetingVoiceControl()
		}
		return mygo.MessageResult{Button: 1}, nil
	}
	sendMeetingCommand = func(p *sglive.Run, words string) {
		if p != a.bar.process || words != "打开字幕" {
			t.Fatal(words)
		}
		sends++
	}
	add := func(source meeting.Source, text string) {
		n := len(a.meetSnap.Segments)
		a.meetSnap.Segments = append(a.meetSnap.Segments, meeting.Segment{ID: "segment", Source: source, Text: text, StoreIdx: n, Start: time.Second, End: 2 * time.Second, Final: n%2 == 0})
		a.syncMeetingVoiceControl()
	}
	add(meeting.SourceSystem, "SGLive 打开字幕")
	for _, it := range a.trayItems() {
		if it.Label == "System audio control" {
			it.Click(it, nil)
		}
	}
	if a.meetingVoice == nil {
		t.Fatal("meeting menu did not opt in")
	}
	a.meetSnap.Elapsed = 2 * time.Second
	a.meetSnap.Live = map[meeting.Source]string{meeting.SourceSystem: "SGLive 打开字幕"}
	add(meeting.SourceMic, "SGLive 打开字幕")
	add(meeting.SourceSystem, "不是 SGLive 打开字幕")
	add(meeting.SourceSystem, "SGLiveX 打开字幕")
	add(meeting.SourceSystem, "SGLive，确认")
	add(meeting.SourceSystem, "SGLive, confirm.")
	add(meeting.SourceSystem, "SGLive please\nnext")
	if reviews != 0 {
		t.Fatal("off, microphone, partial or unaddressed audio triggered a prompt")
	}
	add(meeting.SourceSystem, "S G Live，打开字幕")
	a.syncMeetingVoiceControl()
	if reviews != 1 || sends != 0 {
		t.Fatal("cancelled command replayed")
	}
	add(meeting.SourceSystem, "SGLive打开字幕")
	if reviews != 2 || sends != 1 {
		t.Fatal("reviewed command did not send once")
	}
	add(meeting.SourceSystem, "sglive: 打开字幕")
	if reviews != 3 || sends != 1 || a.meetingVoice != nil {
		t.Fatal("pause did not revoke pending review")
	}
	a.meetSnap.State = meeting.StateRecording
	add(meeting.SourceSystem, "SGLive 打开字幕")
	if reviews != 3 {
		t.Fatal("automatically resumed after pause")
	}
}

func TestMeetingVoiceControlFreshness(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.meetMgr = nil
	oldReview, oldSend := reviewMeetingCommand, sendMeetingCommand
	t.Cleanup(func() { reviewMeetingCommand, sendMeetingCommand = oldReview, oldSend })
	a.prefs.Features.SGLive.On = true
	a.bar.process = &sglive.Run{}
	a.bar.view.Phase = sgliveOpen
	a.meetSnap = meeting.Snapshot{ID: "call", State: meeting.StateRecording, Mode: meeting.ModeMeeting}
	a.prefs.Features.SGLive.MeetingVoice = true
	a.toggleMeetingVoice()
	now := time.Now()
	a.now = func() time.Time { return now }
	reviews := 0
	reviewMeetingCommand = func(options mygo.MessageOptions) (mygo.MessageResult, error) {
		reviews++
		if !strings.Contains(options.Detail, "Estimated speaker 2") || options.DefaultButton != 0 || options.CancelButton != 0 {
			t.Fatal(options)
		}
		switch reviews {
		case 1:
			now = now.Add(time.Second) // A nine-second-old line expires exactly now.
		case 2:
			a.toggleMeetingVoice()
			a.toggleMeetingVoice()
		case 3:
			a.meetSnap.Elapsed += 10 * time.Second // The recording advanced while the dialog was open.
		case 4:
			a.bar.process = &sglive.Run{}
		}
		return mygo.MessageResult{Button: 1}, nil
	}
	sendMeetingCommand = func(*sglive.Run, string) { t.Fatal("stale approval sent a command") }
	a.meetSnap.Elapsed = 20 * time.Second
	add := func(end time.Duration) {
		a.meetSnap.Segments = append(a.meetSnap.Segments, meeting.Segment{
			ID: "s", Source: meeting.SourceSystem, Speaker: "s2", StoreIdx: len(a.meetSnap.Segments),
			Text: "SGLive, open captions", Start: end - time.Second, End: end,
		})
	}
	add(21 * time.Second) // Invalid timestamp after the end of the recording.
	add(10 * time.Second)
	a.syncMeetingVoiceControl()
	add(17 * time.Second)
	add(18 * time.Second)
	a.syncMeetingVoiceControl()
	a.bar.view.Typing = true
	add(19 * time.Second)
	a.syncMeetingVoiceControl()
	a.bar.view.Typing = false
	a.syncMeetingVoiceControl()
	if reviews != 0 {
		t.Fatal("prompted for stale, ambiguous or suppressed audio")
	}
	for n := 1; n <= 4; n++ {
		a.meetSnap.Elapsed += time.Second
		if n == 1 {
			add(a.meetSnap.Elapsed - 9*time.Second)
		} else {
			add(a.meetSnap.Elapsed)
		}
		a.syncMeetingVoiceControl()
		if reviews != n {
			t.Fatal("missing prompt", n)
		}
	}
}

func TestMeetingRequestBoundaries(t *testing.T) {
	for _, s := range []string{"SGLive, YES!", "SGLive, Yes. Go ahead.", "SGLive 好的，确认发送", "SGLive, go   ahead!", "SGLive，确认发送。", "SGLive 允许一次。", "SGLive 批准", "SGLive, " + strings.Repeat("界", 241), "SGLive, ok\u202eabc", "SGLive, hi\u2028next"} {
		if got := meetingRequest(s); got != "" {
			t.Fatalf("accepted %q", got)
		}
	}
}

func TestMeetingVoiceExperiment(t *testing.T) {
	old := sgliveShipped
	t.Cleanup(func() { sgliveShipped = old })
	sgliveShipped = func() bool { return true }
	a, _, tt := newTestApp(t)
	a.navigate("/settings/experiments")
	frames(tt)
	for _, want := range []bool{true, false} {
		if err := tt.ClickControl("SG Live meeting voice control"); err != nil {
			t.Fatal(err)
		}
		frames(tt)
		if a.settings.Get().Features.SGLive.MeetingVoice != want {
			t.Fatal("meeting voice setting did not persist", want)
		}
	}
}

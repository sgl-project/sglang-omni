package meeting_test

import (
	"context"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

// The test drives capture independently of the meeting's elapsed clock.
type inputMic struct {
	*fakeAudio
	ready chan func()
}

func (m *inputMic) Record(ctx context.Context, id string, p proto.CaptureParams, fn func(session.AudioEvent)) (proto.CaptureResult, error) {
	return m.fakeAudio.Record(ctx, id, p, func(e session.AudioEvent) {
		if e.PCM == nil {
			fn(e)
			return
		}
		m.ready <- func() { fn(session.AudioEvent{PCM: &proto.PCMParams{Job: id, Data: make([]byte, asr.BytesPerSecond)}}) }
	})
}

type minutesRecorder struct{ prompts []string }

func (r *minutesRecorder) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	for _, msg := range req.Messages {
		r.prompts = append(r.prompts, msg.Content)
	}
	return (stubLLM{}).Chat(ctx, req)
}

func TestVoiceInputsOnlyFilterMinutes(t *testing.T) {
	ctx := t.Context()
	dir := t.TempDir()
	db, err := sqlitestore.Open(ctx, filepath.Join(dir, "db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	clk := newFakeClock(time.Unix(1700000000, 0))
	prefs := settings.Meeting{NoAutoSummary: true, NoFinalPass: true}
	chat := new(minutesRecorder)
	mic := &inputMic{newFakeAudio(nil), make(chan func(), 1)}
	cfg := meeting.Config{FreeSpace: func(string) (int64, error) { return meeting.DiskMinStartBytes() + 1, nil }, Store: db.Meetings(), Dir: filepath.Join(dir, "meetings"), Now: clk.Now,
		Mic: mic, System: newFakeAudio(nil), Settings: func() settings.Meeting { return prefs },
		Privacy: func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
		LLM:     func(context.Context, string) (meeting.SummaryChat, error) { return chat, nil }}
	m := meeting.NewManager(cfg)
	id, err := m.Start(ctx, meeting.StartRequest{Mode: meeting.ModeMeeting})
	if err != nil {
		t.Fatal(err)
	}
	// The first mic sample arrives eight seconds after the meeting starts.
	clk.Advance(8 * time.Second)
	emit := <-mic.ready
	second := func() { clk.Advance(time.Second); emit() }
	second()
	m.VoiceInput(id, "task", true, time.Time{})
	second()
	m.VoiceInput(id, "wrong", false, time.Time{})
	second()
	if err = m.Pause(ctx, id); err != nil {
		t.Fatal(err)
	}
	clk.Advance(time.Minute)
	m.VoiceInput(id, "task", false, clk.Now())
	if err = m.Resume(ctx, id); err != nil {
		t.Fatal(err)
	}
	emit = <-mic.ready
	second()
	heard := clk.Now()
	second()
	m.VoiceInput(id, "dictation", true, heard)
	stop := clk.Now()
	second()
	m.VoiceInput(id, "dictation", false, stop)
	if err = m.Finish(ctx, id); err != nil {
		t.Fatal(err)
	}
	mt, _, err := db.Meetings().Meeting(ctx, id)
	if err != nil || mt.VoiceInputs != "[[1000,3000],[4000,5000]]" {
		t.Fatalf("intervals %q, %v", mt.VoiceInputs, err)
	}
	rows := []store.MeetingSegment{
		{Source: store.SegmentMic, Speaker: "me", StartMS: 1100, EndMS: 2200, Text: "personalTask"},
		{Source: store.SegmentMic, Speaker: "me", Final: true, StartMS: 4000, EndMS: 5100, Text: "personalDictation"},
		{Source: store.SegmentSystem, Speaker: "me", StartMS: 1100, EndMS: 2200, Text: "remoteVoice"},
		{Source: store.SegmentMic, Speaker: "me", Final: true, StartMS: 800, EndMS: 1600, Text: "crossingBoundary"},
		{Source: store.SegmentMic, Speaker: "s2", StartMS: 1200, EndMS: 1800, Text: "otherSpeaker"},
		{Source: store.SegmentMic, StartMS: 1300, EndMS: 1500, Text: "unknownSpeaker"},
		{Source: store.SegmentMic, Speaker: "me", StartMS: 5100, EndMS: 5800, Text: "meetingDecision"},
	}
	for i := range rows {
		rows[i].Idx = i
	}
	if err = db.Meetings().AppendSegments(ctx, mt.Seq, rows[:2]); err != nil {
		t.Fatal(err)
	}
	if err = db.Meetings().SetMeetingSummary(ctx, id, "private title", "private summary"); err != nil {
		t.Fatal(err)
	}
	prefs.ExcludeVoiceInputs = true
	if err = m.GenerateMeetingSummary(ctx, id); err != nil {
		t.Fatal(err)
	}
	cleared, original, err := db.Meetings().Meeting(ctx, id)
	if err != nil || cleared.Summary != "" || cleared.Title != "" || len(original) != 2 || len(chat.prompts) != 0 {
		t.Fatalf("all personal input: summary cleared %v, rows %d, prompts %d, error %v", cleared.Summary == "" && cleared.Title == "", len(original), len(chat.prompts), err)
	}
	if err = db.Meetings().AppendSegments(ctx, mt.Seq, rows[2:]); err != nil {
		t.Fatal(err)
	}
	// Regenerate using a fresh manager: no reliance on the recording session.
	m = meeting.NewManager(cfg)
	for _, on := range []bool{false, true, false} {
		prefs.ExcludeVoiceInputs = on
		chat.prompts = nil
		if err = m.GenerateMeetingSummary(ctx, id); err != nil {
			t.Fatal(err)
		}
		prompt := strings.Join(chat.prompts, " ")
		for i, row := range rows {
			if strings.Contains(prompt, row.Text) != (!on || i >= 2) {
				t.Fatalf("filter %v, unexpected inclusion for %s: %s", on, row.Text, prompt)
			}
		}
		saved, after, err := db.Meetings().Meeting(ctx, id)
		if err != nil || len(after) != len(rows) || saved.VoiceInputs != mt.VoiceInputs || saved.Audio != mt.Audio {
			t.Fatalf("source changed: %v, rows %d", err, len(after))
		}
		for i, row := range rows {
			if after[i].Text != row.Text {
				t.Fatal("transcript changed")
			}
		}
	}
}

func TestVoiceInputAcrossPause(t *testing.T) {
	for _, tc := range []struct {
		name          string
		before, after bool
		want          string
	}{
		{"continued", true, true, "[[0,1000],[2000,3000]]"},
		{"stopped while paused", true, false, "[[0,1000]]"},
		{"started while paused", false, true, "[[2000,3000]]"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			r := newCaptureRig(t)
			clk := newFakeClock(time.Unix(1700000000, 0))
			mic := &inputMic{r.mic, make(chan func(), 1)}
			// The system track runs one second longer before the pause.
			// Resume pads the mic file, but that silence is not personal speech.
			r.sys.pcm = make([]byte, 2*asr.BytesPerSecond)
			r.sys.hostMS = []float64{1000, 64000}
			m := meeting.NewManager(meeting.Config{
				Mic: mic, System: r.sys, Store: r.meetings, Dir: r.dir, Now: clk.Now,
				Settings: func() settings.Meeting { return settings.Meeting{NoAutoSummary: true, NoFinalPass: true} },
			})
			r.m = m
			id, err := m.Start(ctx, meeting.StartRequest{Mode: meeting.ModeMeeting})
			if err != nil {
				t.Fatal(err)
			}
			if tc.before {
				m.VoiceInput(id, "task", true, clk.Now())
			}
			clk.Advance(time.Second)
			(<-mic.ready)()
			if err := m.Pause(ctx, id); err != nil {
				t.Fatal(err)
			}
			clk.Advance(time.Minute)
			if tc.before != tc.after {
				m.VoiceInput(id, "task", tc.after, clk.Now())
			}
			if err := m.Resume(ctx, id); err != nil {
				t.Fatal(err)
			}
			clk.Advance(time.Second)
			emit := <-mic.ready
			emit()
			m.VoiceInput(id, "task", false, clk.Now())
			clk.Advance(time.Second)
			emit()
			if err := m.Finish(ctx, id); err != nil {
				t.Fatal(err)
			}
			mt, _, err := r.meetings.Meeting(ctx, id)
			if err != nil || mt.VoiceInputs != tc.want {
				t.Fatalf("intervals %q, want %q, error %v", mt.VoiceInputs, tc.want, err)
			}
		})
	}
}

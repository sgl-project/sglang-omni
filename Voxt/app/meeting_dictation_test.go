package main

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/hehehai/actnowkit/sounds"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// dictationFrameAudio counts the frames of the microphone capture itself,
// rather than the meeting's live state, which can stay recording with no audio.
type dictationFrameAudio struct {
	session.Audio
	mu     sync.Mutex
	frames int
	jobs   map[string]int
}

func (a *dictationFrameAudio) Record(ctx context.Context, id string, p proto.CaptureParams, fn func(session.AudioEvent)) (proto.CaptureResult, error) {
	return a.Audio.Record(ctx, id, p, func(ev session.AudioEvent) {
		if ev.PCM != nil {
			a.mu.Lock()
			a.frames++
			if a.jobs == nil {
				a.jobs = map[string]int{}
			}
			a.jobs[id]++
			a.mu.Unlock()
		}
		fn(ev)
	})
}

func (a *dictationFrameAudio) count() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.frames
}

func (a *dictationFrameAudio) captureJobs() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return len(a.jobs)
}

// A dictation begun while a meeting records hears the meeting's
// microphone: the helper records one capture.start at a time, and the
// dictation used to end at once with "No sound came from any microphone."
func TestDictationDuringAMeeting(t *testing.T) {
	for _, mode := range []meeting.Mode{meeting.ModeMeeting, meeting.ModeSubtitles, meeting.ModeRecording} {
		t.Run(string(mode), func(t *testing.T) {
			s := meetingOfWords(t, "we dictate during the meeting", func(st *settings.Settings) {
				st.Features.Meeting.Mode = string(mode)
			})
			audio := &dictationFrameAudio{Audio: s.mic().Audio}
			s.mic().Audio = audio
			s.startMeeting()
			s.pump("the meeting", func() bool { return s.meetSnap.State == meeting.StateRecording })
			tap(s, "transcribe/0", textEditApp)
			s.pump("the dictation", func() bool { return s.sess.State == session.Recording || s.sess.State.Ended() })
			if s.sess.State != session.Recording {
				t.Fatalf("the dictation during the meeting: %s %+v", s.sess.State, s.sess.Problem)
			}
			s.drain(300 * time.Millisecond) // some of the meeting's audio
			during := audio.count()
			tap(s, "transcribe/0", textEditApp)
			s.pump("its end", func() bool { return s.sess.State.Ended() })
			if s.sess.State != session.Done || s.sess.Problem != nil || s.sess.Result == "" || !s.meetingActive() {
				t.Fatalf("the dictation's end: %s %+v, meeting %s", s.sess.State, s.sess.Problem, s.meetSnap.State)
			}
			if mode != meeting.ModeSubtitles {
				if audio.captureJobs() != 1 {
					t.Fatalf("the meeting and the dictation opened %d microphone captures, want one", audio.captureJobs())
				}
				if audio.count() <= during {
					t.Fatalf("the meeting stopped receiving microphone frames when the dictation ended: %d frames, was %d", audio.count(), during)
				}
			}
			s.meetingFinish()
			s.pump("the meeting's end", func() bool { return !s.meetingActive() })
		})
	}
}

// Translate and Rewrite use the same meeting microphone as Transcribe. Their
// completed results go to the target app, without ending the meeting.
func TestVoiceFeaturesDuringAMeeting(t *testing.T) {
	for _, tc := range []struct{ name, binding, chat, result string }{
		{name: "translate", binding: "translate/0", chat: "你好", result: "你好"},
		{name: "rewrite", binding: "rewrite/0", chat: `{"title":"Short","content":"Shorter"}`, result: "Shorter"},
	} {
		for _, mode := range []meeting.Mode{meeting.ModeMeeting, meeting.ModeSubtitles, meeting.ModeRecording} {
			t.Run(tc.name+"/"+string(mode), func(t *testing.T) {
				chat := &fakeChat{text: tc.chat}
				model := &streamAndFile{
					fakeStreamer: fakeStreamer{final: "we speak during this meeting", partial: "we speak during this meeting"},
					file:         &fakeTranscriptions{text: "we speak during this meeting"},
				}
				svc := withChat(&fakeLocal{ASRP: model}, chat)
				s := newSessionApp(t, "", func(st *settings.Settings) {
					st.Features.Meeting.NoFinalPass, st.Features.Meeting.NoAutoSummary = true, true
					st.Features.Meeting.Mode = string(mode)
					st.Features.Translate.Target = "zh-Hans"
					st.Features.Translate.ShowCard = true
					st.Features.Rewrite.ShowCard = true
				}, svc)
				useTestSounds(t, s.app)
				s.playSound = func(sounds.Target) {}
				s.startMeeting()
				s.pump("the meeting", func() bool { return s.meetSnap.State == meeting.StateRecording })
				tap(s, tc.binding, textEditApp)
				s.pump("the voice entry", func() bool { return s.sess.State == session.Recording || s.sess.State.Ended() })
				if s.sess.State != session.Recording {
					t.Fatalf("%s during the meeting: %s %+v", tc.name, s.sess.State, s.sess.Problem)
				}
				s.drain(400 * time.Millisecond)
				tap(s, tc.binding, textEditApp)
				s.pump("its end", func() bool { return s.sess.State.Ended() })
				if s.sess.State != session.Done || s.sess.Problem != nil || s.sess.Result != tc.result || !s.meetingActive() {
					t.Fatalf("%s's end: %s %+v, meeting %s", tc.name, s.sess.State, s.sess.Problem, s.meetSnap.State)
				}
				s.insertAnswer()
				s.pump("the result's insertion", func() bool { return len(s.pasted()) > 0 })
				if p := s.pasted(); len(p) != 1 || p[0].Text != tc.result {
					t.Fatalf("%s's result did not reach the target app: %+v", tc.name, p)
				}
				s.meetingFinish()
				s.pump("the meeting's end", func() bool { return !s.meetingActive() })
			})
		}
	}
}

// The meeting's hold turns SGLive's microphone off; it must not turn Voxt's
// own dictation into a second, busy microphone capture.
func TestDictationWithSGLiveMicHeldByMeeting(t *testing.T) {
	b := newBarApp(t, "", func(st *settings.Settings) {
		st.Features.Meeting.NoFinalPass, st.Features.Meeting.NoAutoSummary = true, true
		st.Features.Transcribe.Enhance = false
	})
	useTestSounds(t, b.app)
	b.playSound = func(sounds.Target) {}
	b.openSGLive(false)
	b.phase(sgliveOpen)
	b.startMeetingThen(meeting.ModeMeeting, func(msg string, err error) { t.Errorf("%s: %v", msg, err) })
	b.pump("the meeting", func() bool { return b.meetSnap.State == meeting.StateRecording })
	b.said(`{"hold":true}`, 1)
	if b.bar.wantMic {
		t.Fatal("SGLive's microphone is on while the meeting holds it")
	}
	b.heard.setText("dictated while the meeting holds SGLive")
	tap(b.sessionApp, "transcribe/0", textEditApp)
	b.pump("the dictation", func() bool { return b.sess.State == session.Recording || b.sess.State.Ended() })
	if b.sess.State != session.Recording {
		t.Fatalf("the dictation with SGLive held: %s %+v", b.sess.State, b.sess.Problem)
	}
	b.drain(300 * time.Millisecond)
	tap(b.sessionApp, "transcribe/0", textEditApp)
	b.pump("the dictation's end", func() bool { return b.sess.State.Ended() })
	if b.sess.State != session.Done || b.sess.Problem != nil || b.sess.Result != "dictated while the meeting holds SGLive" || !b.meetingActive() {
		t.Fatalf("the dictation's end: %s %+v, meeting %s", b.sess.State, b.sess.Problem, b.meetSnap.State)
	}
	b.said(`{"hold":true}`, 1)
	if err := b.meetMgr.Discard(t.Context(), b.meetSnap.ID); err != nil {
		t.Fatal(err)
	}
	b.pump("the meeting's end", func() bool { return !b.meetingActive() })
}

func TestTaskDuringMeetingLeavesChatFocused(t *testing.T) {
	s := meetingOfWords(t, "make a list of the agenda items", func(st *settings.Settings) {
		st.Features.TasksOn, st.Features.TaskTold = true, true
		st.Features.Task = settings.Hotkey{Keys: "RightShift", Trigger: settings.TriggerTap}
		st.Features.ReturnFinishes = true
	})
	s.startMeeting()
	s.pump("meeting", func() bool { return s.meetSnap.State == meeting.StateRecording })
	tap(s, hotkey.Task, textEditApp)
	s.pump("task", func() bool { return s.sess.State == session.Recording || s.sess.State.Ended() })
	if !s.sess.Task || s.sess.State != session.Recording || s.returnFinishes() || s.panel.keyed {
		t.Fatalf("task %s, focus %v, Return %v", s.sess.State, s.panel.keyed, s.returnFinishes())
	}
	s.pump("meeting microphone", func() bool {
		return s.sess.LevelCount >= 8 && (len(s.meetSnap.Live) > 0 || len(s.meetSnap.Segments) > 0)
	})
	tap(s, hotkey.Task, textEditApp)
	s.pump("task draft", func() bool { return s.sess.State.Ended() })
	if s.tasksUI.draft == "" || s.panel.keyed || !s.panelVisible() || !s.meetingActive() {
		t.Fatalf("task %s, focus %v, problem %v", s.sess.State, s.panel.keyed, s.sess.Problem)
	}
	s.meetingFinish()
	s.pump("meeting ends", func() bool { return !s.meetingActive() })
}

package main

import (
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/hehehai/actnowkit/sounds"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

var escapeKey = proto.HotkeyEventParams{Binding: proto.HotkeyCancel, Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap}

func (b *barApp) record(kind store.Kind) {
	b.t.Helper()
	b.startSession(session.StartRequest{Kind: kind})
	b.pump("the recording", func() bool { return b.sess.State == session.Recording })
}

// TestSGLiveHeldWhileFeaturesSwitch: a recording that becomes another feature's,
// also Ask with its box, is still one recording, and SGLive's shortcut is no
// feature that it switches to.
func TestSGLiveHeldWhileFeaturesSwitch(t *testing.T) {
	b := newBarApp(t, "")
	b.openSGLive(false)
	b.phase(sgliveOpen)
	b.record(store.KindTranscribe)
	b.said(`{"hold":true}`, 1)
	id := b.sess.ID
	tab := hotkey.ModeBindings(b.modeHotkeyGeneration(), nil)[0].ID
	for _, kind := range []store.Kind{store.KindTranslate, store.KindRewrite} {
		b.hotkeyFired(proto.HotkeyEventParams{Binding: tab, Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap})
		b.pump(string(kind), func() bool { return b.sess.Kind == kind })
		if b.press(); b.sess.ID != id || b.sess.Kind != kind || b.sess.State != session.Recording || b.bar.wantMic {
			t.Fatalf("SGLive's shortcut during %s: %+v, microphone %t", kind, b.sess, b.bar.wantMic)
		}
	}
	b.said(`{"hold":false}`, 0)
	b.cancelSession()
	b.said(`{"hold":false}`, 1)
	b.said(`{"hold":true}`, 1)
}

// TestSGLiveDuringAMeeting: a meeting, subtitles and a voice memo turn the microphone
// off as they begin, once, and the shortcut turns it on. Only a dictation within one
// holds it.
func TestSGLiveDuringAMeeting(t *testing.T) {
	b := newBarApp(t, "", func(s *settings.Settings) {
		s.Features.Meeting.NoFinalPass, s.Features.Meeting.NoAutoSummary = true, true
	})
	useTestSounds(t, b.app)
	b.playSound = func(sounds.Target) {}
	b.openSGLive(true)
	b.phase(sgliveOpen)
	b.said(`{"mic":true}`, 1)
	recording := func() bool { return b.meetSnap.State == meeting.StateRecording }
	for i, mode := range []meeting.Mode{meeting.ModeMeeting, meeting.ModeCaptions, meeting.ModeRecording} {
		b.startMeetingThen(mode, func(msg string, err error) { t.Errorf("%s: %s %v", mode, msg, err) })
		b.pump(string(mode), recording)
		b.said(`{"mic":false}`, i+1)
		b.said(`{"raw_mic":true}`, i+1)
		b.said(`{"hold":true}`, i)
		b.press()
		b.said(`{"stop_or_mic":true}`, i+1)

		if err := b.meetMgr.Pause(t.Context(), b.meetSnap.ID); err != nil {
			t.Fatal(err)
		}
		b.pump("the pause", func() bool { return b.meetSnap.State == meeting.StatePaused })
		if err := b.meetMgr.Resume(t.Context(), b.meetSnap.ID); err != nil {
			t.Fatal(err)
		}
		b.pump("the rest", recording)
		b.said(`{"raw_mic":false}`, i)

		b.record(store.KindTranscribe)
		b.said(`{"hold":true}`, i+1)
		b.cancelSession()
		b.said(`{"hold":false}`, i+1)
		if err := b.meetMgr.Discard(t.Context(), b.meetSnap.ID); err != nil {
			t.Fatal(err)
		}
		b.pump("the end of "+string(mode), func() bool { return !b.meetingActive() })
		b.said(`{"raw_mic":false}`, i+1)
		if b.said(`{"mic":false}`, i+1); !b.bar.wantMic {
			t.Errorf("%s: the pause or the end turned the microphone off", mode)
		}
	}
}

// TestSGLiveMeetingBeginsWhileItStarts: a meeting that begins before SGLive is
// ready turns the microphone it was opened with off; the bar opens without it.
func TestSGLiveMeetingBeginsWhileItStarts(t *testing.T) {
	needsAllOfMacOS(t)
	b := newBarApp(t, "", func(s *settings.Settings) {
		s.Features.Meeting.NoFinalPass, s.Features.Meeting.NoAutoSummary = true, true
	})
	useTestSounds(t, b.app)
	b.playSound = func(sounds.Target) {}
	waitForPermissions(t, time.Minute)
	b.gateway.Allow(t, allowed(false, false, false))
	b.press()
	b.pump("the wait for a permission", func() bool { return b.sgliveNow().Missing != "" })
	b.startMeetingThen(meeting.ModeMeeting, func(msg string, err error) { t.Errorf("%s %v", msg, err) })
	b.pump("the meeting", func() bool { return b.meetSnap.State == meeting.StateRecording })
	b.drain(50 * time.Millisecond)
	b.gateway.Allow(t, allowed(true, true, true))
	b.phase(sgliveOpen)
	if b.bar.wantMic {
		t.Fatal("the bar opened with the microphone that the meeting turned off")
	}
	b.said(`{"raw_mic":true}`, 1)
	b.press()
	b.said(`{"stop_or_mic":true}`, 1)
}

// TestSGLiveWhileAShortcutIsRecorded: the keys go to the button, so SGLive's own
// shortcut opens nothing. It still stops a task, and Esc does not.
func TestSGLiveWhileAShortcutIsRecorded(t *testing.T) {
	b := newBarApp(t, "")
	b.keyRec.ID = "note/0"
	if b.press(); b.bar.gone != nil {
		t.Fatal("the shortcut opened the bar")
	}
	b.openSGLive(false)
	b.phase(sgliveOpen)
	b.hotkeyFired(escapeKey)
	b.press()
	b.said(`{"stop":true}`, 1)
	if b.bar.wantMic {
		t.Error("the shortcut opened the microphone")
	}
}

// TestSGLiveInTheVoicePanel: its notice never takes the place of a recording, shows
// on a card that is open and leads to its settings. Esc closes the card and leaves
// the task alone.
func TestSGLiveInTheVoicePanel(t *testing.T) {
	b := newBarApp(t, "")
	b.openSGLive(false)
	b.phase(sgliveOpen)
	b.record(store.KindTranscribe)
	b.gateway.Crash(t, b.run(1))
	b.phase(sgliveFailed)
	if mode := b.overlayModeNow(); b.notice == nil || mode != ovRecording {
		t.Errorf("during a recording: %s, notice %+v", mode, b.notice)
	}
	b.cancelSession()
	b.pump("the end of the recording", func() bool { return b.sess.State.Ended() })

	b.openSGLive(false)
	b.phase(sgliveOpen)
	b.app.answer = answerCard{open: true, id: "1", kind: store.KindRewrite, text: "an answer"}
	b.sgliveSlow(t.Context(), "The model", actionSGLive)
	if card := b.cachedCard(); card.Message != b.notice.text || card.NoticeActionLabel != "SGLive settings" {
		t.Errorf("on the card: %q, button %q", card.Message, card.NoticeActionLabel)
	}
	if b.noticeAction(actionSGLive); b.shownPath() != sgliveSetupPath {
		t.Errorf("the button opened %s", b.shownPath())
	}
	b.hotkeyFired(escapeKey)
	if b.app.answer.open {
		t.Error("the card is still open")
	}
	b.press()
	b.said(`{"stop_or_mic":true}`, 1)
	b.said(`{"stop":true}`, 0)
}

// TestSGLiveTypingBesideACard: a card that waits to replace a selection has
// Return wherever the pointer is, and C too with the pointer on it, but neither
// while the user types in SGLive's bar.
func TestSGLiveTypingBesideACard(t *testing.T) {
	b := newBarApp(t, "")
	b.openSGLive(false)
	b.phase(sgliveOpen)
	b.app.front = proto.App{PID: 530, BundleID: "com.apple.TextEdit"} // a chat app never gives the card C
	b.app.answer = answerCard{open: true, id: "1", kind: store.KindRewrite, text: "an answer", replace: true, target: b.app.front}
	b.syncHotkeys()
	keys := func(copies, inserts bool) {
		t.Helper()
		b.pump("the keys of the card", func() bool {
			return strings.Contains(b.hotkeysSent, `"card.copy/`) == copies && strings.Contains(b.hotkeysSent, `"card.insert/`) == inserts
		})
	}
	keys(false, true)
	b.gateway.ClickField(t, b.run(1))
	keys(false, false)
	b.gateway.ClickField(t, b.run(1))
	keys(false, true)
	b.ov.cardHover = true
	b.syncHotkeys()
	keys(true, true)
	b.gateway.ClickField(t, b.run(1))
	keys(false, false)
	b.gateway.Crash(t, b.run(1))
	keys(true, true)
}

// TestSGLiveMicSounds: the sounds of a recording play when SGLive's microphone
// turns on and off, however it does, and never into a recording. A start has two
// sounds of its own (TestSGLiveStartSounds).
func TestSGLiveMicSounds(t *testing.T) {
	b := newBarApp(t, "")
	useTestSounds(t, b.app)
	var heard []string
	b.playSound = func(s sounds.Target) { heard = append(heard, s.Name) }
	want := func(when string, names ...string) {
		t.Helper()
		if !slices.Equal(heard, names) {
			t.Errorf("%s: %q, want %q", when, heard, names)
		}
		heard = nil
	}
	mic := func(on bool) {
		t.Helper()
		b.pump("the microphone", func() bool { return b.sgliveNow().Mic == on })
	}

	b.openSGLive(true)
	want("at the press", "pebble")
	mic(true)
	want("started", "soft-vibes-start")
	b.sgliveMicIs(b.bar.start, true)
	want("the same state again")
	b.gateway.ClickMic(t, b.run(1))
	mic(false)
	want("a click in the bar", "nib")
	b.setSGLiveMic(true)
	mic(true)
	b.closeSGLive()
	want("closed while it listens", "pebble", "nib")

	b.openSGLive(true)
	mic(true)
	b.gateway.Crash(t, b.run(2))
	b.phase(sgliveFailed)
	want("a crash while it listens", "pebble", "soft-vibes-start", "nib")

	b.openSGLive(true)
	mic(true)
	heard = nil
	b.record(store.KindTranscribe)
	b.said(`{"hold":true}`, 1)
	want("a dictation starts", "pebble")
	b.setSGLiveMic(false)
	mic(false)
	want("off during the dictation")
	b.cancelSession()
	b.said(`{"hold":false}`, 1)
	b.setSGLiveMic(true)
	mic(true)
	want("on after the dictation", "pebble")

	b.updateSettings(func(s *settings.Settings) { s.Audio.StopSound = sounds.None })
	b.setSGLiveMic(false)
	mic(false)
	want("no stop sound chosen")
	b.updateSettings(func(s *settings.Settings) { s.Audio.Sounds = false })
	b.setSGLiveMic(true)
	mic(true)
	want("sounds off")
}

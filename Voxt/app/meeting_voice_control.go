package main

import (
	"regexp"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
)

type meetingVoiceControl struct {
	meetingVoice *meetingVoiceSession
}

type meetingVoiceSession struct {
	id        string
	process   *sglive.Run
	since     time.Duration
	next      int
	reviewing bool
}

const meetingCommandTTL = 10 * time.Second

var meetingAnswer = regexp.MustCompile(`(?i)^(?:(?:确认|确定|是的?|好的|允许(?:一次)?|同意|批准|发送|取消|confirm|allow(?: once)?|approve|ok(?:ay)?|yes(?:,? send it)?|go ahead|send|cancel)[ ，,。.!！?？]*)+$`)

var meetingWake = regexp.MustCompile(`(?i)^s *g *live(?:[ ,，:：、。.!！]+|([\p{Han}]))`)

func meetingRequest(text string) string {
	text = strings.TrimSpace(text)
	match := meetingWake.FindStringSubmatchIndex(text)
	if match == nil {
		return ""
	}
	start := match[1]
	if match[2] >= 0 {
		start = match[2]
	}
	command := strings.TrimSpace(text[start:])
	if utf8.RuneCountInString(command) > 240 || strings.IndexFunc(command, func(r rune) bool { return unicode.IsControl(r) || unicode.In(r, unicode.Cf, unicode.Zl, unicode.Zp) }) >= 0 {
		return ""
	}
	// A spoken answer cannot approve a request or become a new task.
	words := strings.Trim(strings.Join(strings.Fields(command), " "), " .!！。?？,，")
	if words == "" || meetingAnswer.MatchString(words) {
		return ""
	}
	return command
}

func (a *app) canUseMeetingVoice() bool {
	return a.prefs.Features.SGLive.MeetingVoice && a.meetSnap.State == meeting.StateRecording && a.meetSnap.Mode == meeting.ModeMeeting && a.meetSnap.ID != "" &&
		a.prefs.Features.SGLive.On && a.bar.view.Phase == sgliveOpen && a.bar.process != nil && !a.quitting
}

func (a *app) toggleMeetingVoice() {
	if !a.canUseMeetingVoice() {
		return
	}
	if a.meetingVoice != nil {
		a.meetingVoice = nil
	} else {
		s := a.meetSnap
		// The UI may be a snapshot behind the actual recording.
		if a.meetMgr != nil {
			s = a.meetMgr.Current()
			if s.State != meeting.StateRecording || s.Mode != meeting.ModeMeeting || s.ID != a.meetSnap.ID {
				return
			}
		}
		v := &meetingVoiceSession{id: s.ID, process: a.bar.process, since: s.Elapsed}
		for _, seg := range s.Segments {
			v.next = max(v.next, seg.StoreIdx+1)
		}
		a.meetingVoice = v
	}
	a.buildTrayMenu()
}

var reviewMeetingCommand = mygo.Dialog.Message
var sendMeetingCommand = (*sglive.Run).MeetingCommand

func (a *app) syncMeetingVoiceControl() {
	v := a.meetingVoice
	if v == nil {
		return
	}
	if !a.canUseMeetingVoice() || v.id != a.meetSnap.ID || a.bar.process != v.process {
		a.meetingVoice = nil
		return
	}
	var command, speaker string
	var end time.Duration
	count := 0
	// Snapshot.Segments contains committed lines, including file and piece ASR which never mark Final. Live partials are separate.
	for _, seg := range a.meetSnap.Segments {
		if seg.StoreIdx < v.next {
			continue
		}
		v.next = seg.StoreIdx + 1
		if seg.ID == "" || seg.Source != meeting.SourceSystem || seg.Speaker == "me" ||
			seg.Start < v.since || seg.End <= seg.Start || seg.End > a.meetSnap.Elapsed ||
			a.meetSnap.Elapsed-seg.End >= meetingCommandTTL ||
			v.reviewing || a.bar.view.Typing {
			continue
		}
		if text := meetingRequest(seg.Text); text != "" {
			count++
			command, speaker, end = text, seg.Speaker, seg.End
		}
	}
	// Do not pick a winner when several people spoke in the same update.
	if count != 1 {
		return
	}
	v.reviewing = true
	// Recognition latency counts against the same deadline as local review.
	expires := a.now().Add(meetingCommandTTL - (a.meetSnap.Elapsed - end))
	options := meetingCommandDialog(command, speaker)
	a.async(func() {
		result, err := reviewMeetingCommand(options)
		a.post(func() {
			v.reviewing = false
			if err != nil || !a.now().Before(expires) || result.Button != 1 || v != a.meetingVoice || !a.canUseMeetingVoice() || a.bar.view.Typing || a.bar.process != v.process || a.meetSnap.ID != v.id {
				return
			}
			s := a.meetSnap
			if a.meetMgr != nil {
				s = a.meetMgr.Current()
			}
			if s.State != meeting.StateRecording || s.ID != v.id || s.Mode != meeting.ModeMeeting ||
				s.Elapsed < end || s.Elapsed-end >= meetingCommandTTL {
				return
			}
			a.async(func() { sendMeetingCommand(v.process, command) })
		})
	})
}

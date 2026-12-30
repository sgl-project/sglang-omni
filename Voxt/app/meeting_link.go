package main

// Meetings as the UI sees them: internal/meeting.Manager wired to the
// helper's dual capture, the store, and the meetings folder under the
// data directory; snapshots drive the meeting overlay while dictation shares the microphone.

import (
	"cmp"
	"context"
	"errors"
	"net/url"
	"path/filepath"
	"slices"
	"sync/atomic"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/macx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

const meetingLogSource = "meeting"

type meetingState struct {
	micTee     *session.MicTee // mic()
	voiceModel atomic.Pointer[meeting.VoiceModel]
	voiceSetup int
	// speakersWanted is the speaker model the user asked for, until it is installed.
	speakersWanted string
	meetMgr        *meeting.Manager
	meetSnap       meeting.Snapshot
	// meetAction is the failed mode change or Resume the card is still saying.
	meetAction         *meetingActionError
	meetSummarizing    func(id string) (time.Time, bool)          // meetMgr.Summarizing; tests set their own
	meetFinishing      func(id string) (time.Time, float64, bool) // meetMgr.Finishing; tests set their own
	meetingUI          *meetingSettingsUI                         // settings_meeting.go
	meetingDetectState                                            // meeting_detect.go
	meetingANEState                                               // meeting_ane.go: power-saving meeting mode
	// savedNotice is the meeting whose end the card last said (afterMeeting).
	savedNotice string
	// callApps has the meeting apps seen on the microphone, by the detector's key.
	callApps map[string]string
}

func (a *app) openMeetings() {
	if a.host == nil || a.host.sup == nil {
		return
	}
	dir := filepath.Join(a.dataDir(), "meetings")
	a.findMeetingANE()
	a.checkPowerSaving()
	a.downloadMeetingANENeeds()
	a.warmMeetingANE()
	var modelHold local.Holder
	if h, ok := a.local.(local.Holder); ok {
		modelHold = h
	}
	a.meetMgr = meeting.NewManager(meeting.Config{
		Mic:      &meetingAudio{Audio: a.mic(), began: func() { a.post(a.meetingTurnsSGLiveMicOff) }}, // sglive_run_gateway.go
		System:   a.mic().SystemTrack(session.HelperAudio{H: a.host.sup, Method: proto.MethodCaptureSystem}),
		Store:    a.lib.store.Meetings(),
		Dir:      dir,
		Settings: func() settings.Meeting { return a.lib.settings.Get().Features.Meeting },
		Others:   func() []string { return session.TranslateOthers(a.lib.settings.Get()) },
		LiveOnly: func() bool { return a.lib.settings.Get().Features.Meeting.PowerSavingLiveOnly && a.meetingANE() != nil },
		Tuning:   func() settings.MeetingTuning { return a.lib.settings.Get().Tuning.Meeting },
		Clean:    func() settings.CleanTuning { return a.lib.settings.Get().Tuning.Clean },
		Log: func(msg string) {
			a.logs.Append(core.LogEntry{Time: time.Now(), Source: meetingLogSource, Level: core.SeverityInfo, Message: msg})
		},
		Privacy:   func() settings.Privacy { return a.lib.settings.Get().Privacy },
		Now:       time.Now,
		FreeSpace: func(path string) (int64, error) { return diskFree(path), nil },
		ModelHold: modelHold,
		ASR: func(ctx context.Context, src meeting.Source) (meeting.TrackASR, error) {
			return a.meetingTrackASR(ctx, src)
		},
		Diarizer:      a.meetingDiarizer,
		DiarizerReady: a.meetingMTDReady,
		VoiceModel:    a.voiceModel.Load,
		VAD:           a.meetingVAD(),
		Compress:      macx.EncodeAAC,
		Decode:        macx.ReadAudioFile,
		SpeakerModel:  meetingSpeakerModel{services: a.local},
		SpeakerReady:  a.meetingSpeakerReady,
		LLM: func(ctx context.Context, id string) (meeting.SummaryChat, error) {
			chat, _, err := a.local.LLM(ctx, id)
			return chat, err
		},
		LLMIsLocal: a.languageModelIsLocal,
		MainLanguage: func() string {
			return uitext.LangLabel(a.lib.settings.Get().General.MainLanguage)
		},
		Context:         a.meetingTranscriptContext,
		SpeechSettings:  func() (settings.Settings, string) { return a.lib.settings.Get(), i18n.Locale() },
		SystemCaptureOK: a.systemCaptureOK,
		Warn: func(msg string) {
			a.post(func() {
				a.logs.Append(core.LogEntry{Time: time.Now(), Source: meetingLogSource, Level: core.SeverityWarning, Message: msg})
			})
		},
		Updated: func(id string) { a.post(func() { a.meetingUpdated(id) }) },
		SummaryDraft: func(id string, draft meeting.Summary) {
			a.post(func() { a.meetingDraft(id, draft) })
		},
	})
	a.meetSummarizing = a.meetMgr.Summarizing
	a.meetFinishing = a.meetMgr.Finishing
	a.meetMgr.Subscribe(func(s meeting.Snapshot) {
		a.post(func() {
			// Audio and caption callbacks may post in a different order than they committed.
			if s.State == meeting.StateRecording || s.State == meeting.StatePaused {
				s = a.meetMgr.Current()
			}
			a.meetingChanged(s)
		})
	})
	a.meetSnap = a.meetMgr.Current()
	a.async(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		_, _ = a.meetMgr.Recover(ctx)
	})
}

// systemCaptureOK is asked at each meeting start: openMeetings runs before
// the helper's handshake, when its methods are not known yet.
func (a *app) systemCaptureOK() bool {
	return a.host != nil && a.host.sup != nil && a.host.sup.Status().Has(proto.MethodCaptureSystem)
}

// languageModelIsLocal says whether the language model id is served on
// this Mac (a loopback address): its meeting correction does not overlap
// the final pass, which needs the GPU and memory for recognition.
func (a *app) languageModelIsLocal(id string) bool {
	endpoint := ""
	for _, p := range a.prefs.Providers.LLM {
		if p.ID == id {
			endpoint = p.Endpoint
			break
		}
	}
	preset, err := llm.ProviderConfig{ID: id, BaseURL: endpoint}.Resolve()
	if err != nil {
		return false
	}
	u, err := url.Parse(preset.BaseURL)
	return err == nil && core.IsLoopback(u.Hostname())
}

// mic is the microphone a meeting records, which sessions hear while it
// does: the helper records one capture.start at a time.
func (a *app) mic() *session.MicTee {
	if a.micTee == nil {
		a.micTee = &session.MicTee{Audio: session.HelperAudio{H: a.host.sup}}
	}
	return a.micTee
}

func (a *app) meetingActive() bool {
	return a.meetMgr != nil && a.meetSnap.State.Active()
}

func (a *app) meetingChanged(s meeting.Snapshot) {
	prev := a.meetSnap
	a.meetSnap = s
	if s.ID != prev.ID {
		a.meetAction = nil // another meeting's failure is not this card's
	}
	if s.ID != prev.ID || s.State != prev.State {
		a.meetOvUI.menu = meetingMenuNone // a menu for the state it opened in
		a.meetOvUI.question = ""          // and a question
	}
	if s.ID != a.meetStop.id || s.State != meeting.StateRecording && s.State != meeting.StatePaused {
		a.meetStop.id, a.meetStop.next = "", nil // it ended another way
	}
	if s.ID != prev.ID && s.ID != "" {
		a.meetOvAfter.snap = meeting.Snapshot{} // the last meeting's end
	}
	if s.State == meeting.StateFinishing && prev.State != meeting.StateFinishing {
		a.afterMeeting(s)
	}
	if a.mv.read && (s.ID != prev.ID || s.State != prev.State) {
		a.loadMeetings() // the meeting's row was written or its status changed (#3990)
	}
	a.followMeeting(s, prev)
	if prev.State == meeting.StateFinishing && prev.ID != "" && (s.State == meeting.StateDone || s.State == meeting.StateIdle) {
		a.followAfterMeeting(prev.ID) // filed: the card says where it went, once its summary is written
	} else if prev.State == meeting.StateFinishing && s.State == meeting.StateInterrupted && s.ID == a.meetOvAfter.snap.ID {
		a.meetingCardUnfinished() // the pass stopped: the card says so instead of going
	} else if prev.State == meeting.StateFinishing && s.State != meeting.StateFinishing {
		a.closeMeetingCard()
	}
	if s.State.Active() != prev.State.Active() {
		if s.State.Active() {
			// A session may already have muted the call or queued a mute after its cue.
			a.muteSettingChanged(false)
		}
		a.closeMeetingAsk() // meeting_detect.go: it records now
		if !s.State.Active() {
			a.recorded = meetingRecorded{quietAsk: a.recorded.quietAsk} // meeting_detect_end.go
		}
		if a.bar.process != nil {
			a.bar.process.SetRawMic(s.State.Active())
		}
		a.syncMeetingDetect() // an app that records is settled while Voxt does
		a.holdMeetingANE(s.State.Active())
		a.syncCaptionOffer()
	}
	a.syncMicWatch()          // captions look for a presentation (meeting_detect.go)
	a.followRecordedMeeting() // meeting_detect_end.go: quiet, a sound, or ended in Voxt
	if s.State == meeting.StateAsking && s.Mistake && (prev.State != meeting.StateAsking || prev.ID != s.ID) {
		a.keepUnanswered(s.ID)
	}
	a.syncMeetingOverlay()
	a.syncHotkeys()
	if a.tray != nil {
		a.buildTrayMenu()
	}
}

// meetingMistakeWait is how long "Started by mistake?" waits for an
// answer. A meeting that asks blocks dictation and the next meeting, so a
// question nobody answers is answered Keep: nothing is lost.
const meetingMistakeWait = 30 * time.Second

// keepUnanswered keeps meeting id when its question is still open after
// meetingMistakeWait. With history off it waits for the user, as "Save
// this meeting?" does: kept by itself, it would keep what they chose not
// to.
func (a *app) keepUnanswered(id string) {
	a.later(meetingMistakeWait, func() {
		if s := a.meetSnap; s.ID == id && s.State == meeting.StateAsking && s.Mistake && a.prefs.Privacy.KeepHistory {
			a.meetingSave()
		}
	})
}

// meetingModeTranslate is Meeting with each line translated, as the settings saved it before TranslateLines.
const meetingModeTranslate meeting.Mode = "translate"

func meetingModeFrom(pick meeting.Mode) meeting.Mode {
	switch pick {
	case "subtitles": // saved before captions: system audio only, kept on upgrade
		return meeting.ModeSubtitles
	case "captions":
		return meeting.ModeCaptions
	case meetingModeTranslate:
		return meeting.ModeMeeting
	case "recording":
		return meeting.ModeRecording
	default:
		return meeting.ModeMeeting
	}
}

// startMeeting starts one by hand: in the mode the user last picked on the
// card, a Meeting before the first pick and during a call.
func (a *app) startMeeting() {
	pick := cmp.Or(meeting.Mode(a.prefs.Features.Meeting.Mode), meeting.ModeMeeting)
	if a.callAppName() != "" {
		pick = meeting.ModeMeeting
	}
	a.startMeetingThen(pick, nil)
}

// meetingTranslates reports whether a Meeting's lines are translated.
func (a *app) meetingTranslates() bool {
	f := a.prefs.Features.Meeting
	return f.TranslateLines || meeting.Mode(f.Mode) == meetingModeTranslate
}

// meetingShortcut starts a meeting, or ends the one being recorded.
func (a *app) meetingShortcut() {
	switch a.meetSnap.State {
	case meeting.StateRecording, meeting.StatePaused:
		a.requestMeetingFinish()
	default:
		a.startMeeting()
	}
}

// startMeetingThen starts a meeting in pick, a mode of the settings; failed, when not nil, also hears why
// one did not start (the toast is the main window's, which may be closed).
func (a *app) startMeetingThen(pick meeting.Mode, failed func(msg string, err error)) {
	if a.meetMgr == nil {
		return
	}
	req := meeting.StartRequest{
		Mode: meetingModeFrom(pick), Context: a.prefs.Features.Meeting.NextContext,
		MicDevices: slices.Clone(a.prefs.Audio.Devices),
	}
	target, main := a.meetingTranslateTarget()
	translate := req.Mode == meeting.ModeMeeting && a.meetingTranslates()
	if pick == meeting.ModeCaptions {
		req.CaptionTarget, req.CaptionMain = target, main
	}
	a.async(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
		defer cancel()
		id, err := a.meetMgr.Start(ctx, req)
		if err == nil {
			a.post(func() { a.clearNextMeetingContext(req.Context) })
		}
		if err == nil && translate {
			err = a.meetMgr.SetTranslate(id, target, main)
		}
		if errors.Is(err, context.Canceled) {
			// Ended while it started (requestMeetingFinish: a start that
			// hangs has nothing to keep): the user's choice, no failure.
			a.post(func() {
				a.logs.Append(core.LogEntry{Time: time.Now(), Source: meetingLogSource, Level: core.SeverityInfo, Message: "start ended before it recorded: " + err.Error()})
			})
			return
		}
		if err != nil {
			a.post(func() {
				msg := meetingStartProblem(err)
				a.meetingFailed("start", msg, err)
				if failed != nil {
					failed(msg, err)
				}
			})
		}
	})
}

func (a *app) meetingPauseResume() {
	if a.meetMgr == nil || a.meetSnap.ID == "" || a.meetOvPending != "" {
		return // one at a time: the last press is still on its way
	}
	id, target := a.meetSnap.ID, meeting.StatePaused
	switch a.meetSnap.State {
	case meeting.StateRecording:
	case meeting.StatePaused:
		target = meeting.StateRecording
	default:
		return
	}
	a.meetOvPending = target // shown at once (meeting_overlay_window.go)
	a.syncMeetingOverlay()
	a.async(func() {
		ctx := context.Background()
		var err error
		if target == meeting.StatePaused {
			err = a.meetMgr.Pause(ctx, id)
		} else {
			err = a.meetMgr.Resume(ctx, id)
		}
		a.post(func() {
			a.meetOvPending = "" // the manager's state has come (or the press failed)
			if err != nil {
				a.meetAction = &meetingActionError{err: err, resume: true}
				a.meetingLog(core.SeverityWarning, "pause: "+err.Error())
			} else {
				a.meetAction = nil
			}
			a.syncMeetingOverlay()
		})
	})
}

func (a *app) meetingFinish() {
	if a.meetMgr == nil || !a.meetingActive() || a.meetSnap.State == meeting.StateFinishing || a.meetSnap.State == meeting.StateAsking {
		return
	}
	id := a.meetSnap.ID
	a.async(func() {
		ctx := context.Background()
		if err := a.meetMgr.Finish(ctx, id); err != nil {
			a.post(func() {
				a.meetingFailed("finish", i18n.T("Could not end the meeting: %v", err), err)
			})
		}
	})
}

func (a *app) meetingSave() {
	if a.meetMgr == nil || a.meetSnap.State != meeting.StateAsking {
		return
	}
	s := a.meetSnap
	id := s.ID
	a.async(func() {
		if err := a.meetMgr.Save(context.Background(), id); err != nil {
			a.post(func() {
				a.meetingFailed("save", i18n.T("Could not save the meeting: %v", err), err)
			})
			return
		}
		a.post(func() {
			a.loadMeetings()
			if a.meetSnap.ID == id && a.meetSnap.State == meeting.StateFinishing {
				return // its final pass runs: the notice comes once it is filed
			}
			a.afterMeeting(s)
			a.followAfterMeeting(id)
		})
	})
}

func (a *app) meetingReprocess(id string) { a.reprocessMeeting(id, context.Background()) }

// continueMeeting finishes a meeting Voxt quit during: its transcript, then its summary.
func (a *app) continueMeeting(id string) {
	a.meetingReprocess(id)
	a.toast(i18n.T("Finishing the meeting. The transcript fills in, then the summary"))
}

// meetingReprocessSpeech recognises meeting id again with the speech model
// while meetings use the Neural Engine (meeting_ane.go).
func (a *app) meetingReprocessSpeech(id string) {
	a.reprocessMeeting(id, context.WithValue(context.Background(), speechModelPass{}, true))
}

func (a *app) reprocessMeeting(id string, parent context.Context) {
	if a.meetMgr == nil || id == "" {
		return
	}
	a.async(func() {
		ctx, cancel := context.WithTimeout(parent, 2*time.Hour)
		defer cancel()
		if err := a.meetMgr.Reprocess(ctx, id); err != nil {
			a.post(func() {
				a.meetingFailed("reprocess", i18n.T("Could not transcribe the meeting again: %v", err), err)
			})
			return
		}
		a.post(a.loadMeetings)
	})
}

// meetingTranscriptContext is the dictionary a transcript's correction gets,
// as dictation's clean-up has it. What the meeting is about is the meeting's
// own to say: the speech context is about every recording.
func (a *app) meetingTranscriptContext(ctx context.Context) meeting.TranscriptContext {
	prefs := a.lib.settings.Get()
	d := prefs.Dictionary
	tc := meeting.TranscriptContext{Notes: session.PromptDictionary(prefs)}
	if d.Enabled && d.Glossary {
		terms, _ := a.lib.store.Dictionary().List(ctx, "")
		for _, t := range terms {
			if t.Enabled {
				tc.Terms = append(tc.Terms, compose.Term{Term: t.Term, Aliases: t.Aliases})
			}
		}
	}
	return tc
}

// meetingCorrect corrects a stored meeting's transcript with the language
// model, then summarizes it again.
func (a *app) meetingCorrect(id string) {
	if a.meetMgr == nil || id == "" {
		return
	}
	n := &a.mv
	if n.detail != nil && n.detail.id == id {
		n.detail.correcting = true
		a.rebuildMeetingDetail()
	}
	a.async(func() {
		ctx, cancel := context.WithTimeout(context.Background(), time.Hour)
		defer cancel()
		err := a.meetMgr.CorrectAndSummarize(ctx, id)
		a.post(func() {
			if err != nil {
				a.toast(i18n.T("Could not correct the transcript: %v", err))
				a.logs.Append(core.LogEntry{Time: time.Now(), Source: meetingLogSource, Level: core.SeverityWarning, Message: "correct: " + err.Error()})
			}
			if n.detail != nil && n.detail.id == id {
				a.showMeetingDetail(id)
			}
			a.loadMeetings()
		})
	})
}

// meetingSetMode changes what the meeting records; done hears how it went.
func (a *app) meetingSetMode(mode meeting.Mode, done func(err error)) {
	id := a.meetSnap.ID
	a.async(func() {
		err := a.meetMgr.SetMode(context.Background(), id, mode)
		a.post(func() {
			if err != nil {
				a.meetAction = &meetingActionError{err: err, mode: mode}
				a.meetingLog(core.SeverityWarning, "mode: "+err.Error())
			} else {
				a.meetAction = nil
			}
			done(err)
			a.syncMeetingOverlay()
		})
	})
}

func (a *app) meetingDiscard() {
	if a.meetMgr == nil {
		return
	}
	id := a.meetSnap.ID
	repo := a.lib.store.Meetings()
	a.async(func() {
		mt, _, _ := repo.Meeting(context.Background(), id) // its context, before the row goes
		if err := a.meetMgr.Discard(context.Background(), id); err != nil {
			a.post(func() {
				a.meetingFailed("discard", i18n.T("Could not discard the meeting: %v", err), err)
			})
			return
		}
		a.post(func() {
			a.restoreNextMeetingContext(mt.Context)
			a.cardSays(i18n.T("Meeting discarded"))
		})
	})
}

// meetingFailed tells the user an action on the meeting failed, and logs
// it: a failure only in the log looked like a button that did nothing
// (11-15, Start meeting without the speech model).
func (a *app) meetingFailed(what, msg string, err error) {
	a.toast(msg)
	a.logs.Append(core.LogEntry{Time: time.Now(), Source: meetingLogSource, Level: core.SeverityWarning, Message: what + ": " + err.Error()})
}

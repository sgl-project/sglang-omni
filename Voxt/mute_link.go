package main

// The system's output, muted while a session records (Settings → Audio →
// Mute system audio while recording, on by default; docs/behavior.md
// §9.3): internal/outmute decides, the helper's output.* do it. Here it is
// wired to the app: the session's snapshots say when (with the cues: the
// start cue plays first, to be heard, and the stop cue after the output is
// back), the helper's status and notifications reach the controller, and
// an output that cannot be muted is said for a moment in the pill, on the
// live text's line (Voxt's status line), while the recording goes on. So
// is another app's sound as Transcribe starts: Meetings records it.

import (
	"fmt"
	"log"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/hehehai/actnowkit/sounds"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/outmute"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// muteSource is the logs' source of the output's lines.
const muteSource = "audio"

// muteState is the output's mute as the main thread knows it.
type muteState struct {
	mute *outmute.Controller
	// muteJournal is where the helper keeps its claims (main.go: the
	// Application Support folder's output-mute; "" in tests: none).
	muteJournal string
	// muting is the session whose output is muted, or will be once its
	// start cue ended ("" for none).
	muting string
	// pillNote is the line the pill shows for a moment while its session
	// records (the output that cannot be muted, the microphone that
	// changed); seq numbers them, so that a note's timer clears only
	// itself.
	pillNote struct {
		id, text string
		seq      int
	}
}

// Times around the cues: the start cue plays at most startCueMax before
// the output is muted anyway (startCueWait: less for a sound of known
// length); the stop cue waits at most stopCueMax for the output to come
// back.
const (
	startCueMax  = time.Second
	stopCueMax   = 300 * time.Millisecond
	pillNoteTime = 3 * time.Second
	// meetingsHintTime is longer: the hint asks the user to switch features.
	meetingsHintTime = 5 * time.Second
)

// startCueWait is how long the mute waits for the start cue t, unless it
// ends first: its audible part and cueMargin (Voxt's rule: a file's
// trailing silence, Pop's 1.4 s, does not delay the mute), at most
// startCueMax; startCueMax for a sound of unknown length. The family's
// Tally waits 0.5 s, the longest system sound, Submarine, 1.02 s.
func (a *app) startCueWait(t sounds.Target) time.Duration {
	if d := t.Length(a.soundCat); d > 0 {
		return min(d+cueMargin, startCueMax)
	}
	return startCueMax
}

// outputJournal is the helper's journal of claims: in VoxtNew's
// Application Support folder (home), not in Caches, which cache cleaners
// empty — after a crash with the output muted, the journal is what puts
// the speakers back (family audit A9). A journal left in the cache
// directory by an earlier VoxtNew is moved over first.
func outputJournal(home, cacheDir string) string {
	if home == "" {
		return ""
	}
	dir := filepath.Join(home, "output-mute")
	if cacheDir != "" {
		old := filepath.Join(cacheDir, "output-mute")
		if _, err := os.Stat(dir); os.IsNotExist(err) {
			if _, err := os.Stat(old); err == nil {
				if err := os.Rename(old, dir); err != nil {
					log.Printf("audio: moving the output journal to %s: %v", dir, err)
				}
			}
		}
	}
	return dir
}

// openMute makes the controller; connectHelper calls it once the
// supervisor exists.
func (a *app) openMute() {
	logs := a.logs
	a.mute = outmute.New(outmute.Config{
		Output:  outmute.HelperOutput{H: a.host.sup},
		Journal: a.muteJournal,
		Log: func(level, msg string) {
			logs.Append(core.LogEntry{Time: time.Now(), Level: core.Severity(level), Source: muteSource, Message: msg})
		},
		OnUnmutable: func(id string) { a.post(func() { a.showMuteNote(id) }) },
	})
}

// muteHelperChanged tells the controller of a helper that became ready
// (its claims before it are undone first) or went away.
func (a *app) muteHelperChanged(was helper.State, st helper.Status) {
	switch {
	case st.State == helper.Ready && was != helper.Ready:
		a.mute.HelperReady(st.Has(proto.MethodOutputMute))
	case st.State != helper.Ready && was == helper.Ready:
		a.mute.HelperGone()
	}
}

// muteNotified hands the helper's output notifications to the controller.
func (a *app) muteNotified(m proto.Message) {
	switch m.Method {
	case proto.MethodOutputChanged:
		var s proto.OutputState
		if m.DecodeParams(&s) == nil {
			a.mute.Changed(s)
		}
	case proto.MethodOutputReleased:
		var p proto.OutputReleasedParams
		if m.DecodeParams(&p) == nil {
			a.mute.Released(p)
		}
	}
}

// recordingAudio is what a change of the session does to the speakers
// (events.go: onSession): its cue (Settings → Audio → Play sounds) and
// the output's mute. Leaving the recording gives the output back first,
// and the stop cue plays once it is back; entering it mutes the output
// once the start cue played.
func (a *app) recordingAudio(was, s session.Snapshot) {
	cue := recordingCue(was, s)
	sound := a.cueTarget(cue)
	sounds := cue != noCue && sound.Kind != sounds.KindNone && a.playSound != nil
	play := a.playSound
	if id := a.muting; id != "" && (s.ID != id || s.State != session.Recording) {
		a.muting = ""
		a.clearMuteNote(id)
		if sounds && cue == stopCue {
			sounds = false
			once := sync.Once{}
			then := func() { once.Do(func() { a.post(func() { a.async(func() { play(sound) }) }) }) }
			time.AfterFunc(stopCueMax, then) // the output is slow to come back: the cue anyway
			a.mute.Release(id, then)
		} else {
			a.mute.Release(id, nil)
		}
	}
	if s.State == session.Recording && (was.State != session.Recording || was.ID != s.ID) && a.prefs.Audio.MuteOn() && a.mute != nil {
		id := s.ID
		a.muting = id
		engage := func() {
			if a.muting == id && a.sess.ID == id && a.sess.State == session.Recording {
				a.mute.Engage(id)
			}
		}
		if sounds && cue == startCue {
			sounds = false
			wait := a.startCueWait(sound)
			a.async(func() {
				done := make(chan struct{})
				go func() { play(sound); close(done) }()
				select {
				case <-done:
				case <-time.After(wait):
				}
				a.post(engage)
			})
		} else {
			engage()
		}
	}
	if sounds {
		a.async(func() { play(sound) })
	}
}

// muteSettingChanged follows Settings → Audio → Mute system audio while
// recording: turned off during a recording, its output comes back now.
func (a *app) muteSettingChanged(on bool) {
	if id := a.muting; !on && id != "" {
		a.muting = ""
		a.clearMuteNote(id)
		a.mute.Release(id, nil)
	}
}

// closeMute gives the output back as the app quits, before the helper
// stops (which would undo it too).
func (a *app) closeMute() {
	if a.mute != nil {
		a.muting = ""
		a.mute.Close(time.Second)
	}
}

// showMuteNote says in the pill that session id's output could not be
// muted, while it records.
func (a *app) showMuteNote(id string) { a.showPillNote(id, muteNoteText()) }

// clearMuteNote takes that note away (not another one, such as the
// microphone's).
func (a *app) clearMuteNote(id string) { a.clearPillNote(id, muteNoteText()) }

func muteNoteText() string { return i18n.T("This output device cannot be muted. Recording continues.") }

// inputSwitched says in the pill which microphone records now that the
// one in use went away.
func (a *app) inputSwitched(was, s session.Snapshot) {
	if s.ID == was.ID && s.Switched > was.Switched {
		a.showPillNote(s.ID, i18n.T("Switched the microphone to %s. Recording continues.", s.Device))
	}
}

// meetingsHint says in the pill, as Transcribe starts recording while
// another app is in a call, that Transcribe hears only the microphone and
// Meetings records the Mac's sound too; not while a meeting already
// records, not while the meeting card asks, and not when Meetings is hidden.
// The call is one meeting detection found: an app that only keeps its
// input and output open is in none (#4892).
func (a *app) meetingsHint(was, s session.Snapshot) {
	if s.State != session.Recording || was.State == session.Recording && was.ID == s.ID || s.Kind != store.KindTranscribe || s.Try ||
		a.meetingActive() || a.ask.key != "" || !a.detect.InCall() || a.prefs.Features.IsHidden(settings.HideMeetings) || !a.hstatus.Has(proto.MethodOutputPlaying) {
		return
	}
	id := s.ID
	helperCall(a, proto.MethodOutputPlaying, nil, time.Second, func(res proto.OutputPlayingResult, err error) {
		if err != nil {
			a.logs.Append(core.LogEntry{Time: time.Now(), Level: core.SeverityWarning, Source: muteSource, Message: "output.playing: " + err.Error()})
			return
		}
		a.logs.Append(core.LogEntry{Time: time.Now(), Level: core.SeverityDebug, Source: muteSource, Message: fmt.Sprintf("session %s: another app playing: %v", id, res.Others)})
		if res.Others && a.ask.key == "" && !a.meetingActive() && a.detect.InCall() {
			a.showPillNoteFor(id, meetingsHintText(), meetingsHintTime)
		}
	})
}

func meetingsHintText() string {
	return i18n.T("Only your mic is recorded. Use Meetings.")
}

// showPillNote shows text in session id's pill for pillNoteTime, while it
// records.
func (a *app) showPillNote(id, text string) { a.showPillNoteFor(id, text, pillNoteTime) }

// showPillNoteFor shows text in session id's pill for d, while it records.
func (a *app) showPillNoteFor(id, text string, d time.Duration) {
	if a.sess.ID != id || a.sess.State != session.Recording || a.sess.Try {
		return // a try's page shows no pill; a recording that stopped needs no word
	}
	a.pillNote.seq++
	seq := a.pillNote.seq
	a.pillNote.id, a.pillNote.text = id, text
	a.overlaySync()
	a.later(d, func() {
		if a.pillNote.seq == seq {
			a.clearPillNote(id, "")
		}
	})
}

// clearPillNote takes session id's note away (only when it says text,
// unless text is ""); the pill goes back to its size (the live text's
// rule, only growing, is for the speech).
func (a *app) clearPillNote(id, text string) {
	if a.pillNote.id != id || a.pillNote.text == "" || text != "" && a.pillNote.text != text {
		return
	}
	a.pillNote.id, a.pillNote.text = "", ""
	if a.ov.live.id == id {
		a.ov.live.w = 0
	}
	a.overlaySync()
}

// pillSession is the session as the pill shows it: its note on the live
// text's line while it shows (Voxt's status line comes before the text).
func (a *app) pillSession() session.Snapshot {
	return pillSessionFor(a.sess, a.prefs.Overlay.HideLiveText, a.pillNote.id, a.pillNote.text)
}

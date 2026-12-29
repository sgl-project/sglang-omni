package main

// The bar of the SGLive in this app: opening, closing, its shortcut and what
// ends it (docs/sglive.md). The process is in sglive_run_gateway.go, what its
// microphone hears in sglive_run_speech.go, and the check in sglive_run_check.go.

import (
	"cmp"
	"context"
	"errors"
	"time"

	"github.com/hehehai/actnowkit/sounds"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

const sgliveSetupPath = "/settings/sglive"

// A cold gateway can take longer than an ordinary notice. Ready, a failure or
// closing the bar replaces the starting notice.
const sgliveStartNoticeHold = 2 * time.Minute

// sgliveBar is the bar's state. Main thread only, except holds and follow.
type sgliveBar struct {
	bar struct {
		view sgliveView
		// start counts the starts and ends, so that a late word of an
		// earlier process does nothing.
		start   int
		with    sgliveSetup
		process *sglive.Run // while it is open
		// wantMic is what the user asked of the microphone last.
		wantMic bool
		// stopKeys are the ones that the process was told of and its bar shows, and
		// watchedStop those of the helper's configuration; "": Esc.
		stopKeys    string
		watchedStop string
		stop        context.CancelFunc // ends the start or the process
		gone        chan struct{}      // closed when nothing of the last start is left
		// needsSpeech: the problem in view is that no speech model is ready.
		needsSpeech bool
		runErr      error // the cause of a restartable failure, for a change of language
		startNotice int   // the starting notice's sequence; 0: none
	}
	sgliveEdits  []func(*settings.SGLive)
	sgliveSave   <-chan struct{} // closed when the last edit has been written
	sgliveHolds  sgliveHolds
	sgliveFollow sgliveFollow
}

// sgliveSetup is what a bar runs with. If it changes, the bar closes.
type sgliveSetup struct {
	model      settings.TaskModel
	key        string // its mask: enough to see that it is another one
	cloud      string // the cloud recognizer; the ones on this Mac can change under it
	steps      int
	approveAll bool
	polish     bool
}

// sgliveTrouble is why the bar is not there.
type sgliveTrouble struct {
	text, action string // for the user, and the notice's button
	short        string // for the notice, which has one line; "": text
	missing      string // the permission
	failed       bool   // it was starting or open, and can simply start again
}

func (a *app) sgliveNow() sgliveView { return a.bar.view }

// sgliveSetupNow is what a bar would run with now, or what is missing for it.
func (a *app) sgliveSetupNow() (sgliveSetup, *sgliveTrouble) {
	s := a.prefs.Features.SGLive
	id, _, cloud, ready := sgliveHears(a)
	screen, hearing := a.sgliveAgreed()
	setup := sgliveSetup{model: s.Model, steps: s.Steps(), approveAll: s.ApproveAll, polish: s.Polish, key: a.keyMasks[providers.Account(local.LLM, s.Model.Provider)]}
	if cloud {
		setup.cloud = id + " " + a.cloudRecognizerAddress(id)
	}
	switch {
	case s.Model.Provider == "":
		return setup, &sgliveTrouble{text: i18n.T("Choose a model for SGLive in its settings."), action: actionSGLive}
	case !a.pictureModelStands(s.Model):
		return setup, &sgliveTrouble{text: i18n.T("The service of SGLive's model changed. Choose a model again in the settings of SGLive."), action: actionSGLive}
	case !ready:
		return setup, &sgliveTrouble{text: i18n.T("SGLive needs a speech model to hear you. Download one, or set up an online service, in Settings › Models."), action: actionModels}
	case !screen || !hearing:
		return setup, &sgliveTrouble{text: i18n.T("Before SGLive opens, read and allow what it sends in its settings."), action: actionSGLive}
	}
	return setup, nil
}

// openSGLive opens the bar, or tells what is missing.
func (a *app) openSGLive(mic bool) {
	b := &a.bar
	if !a.prefs.Features.SGLive.On || !sgliveShipped() {
		return
	}
	switch b.view.Phase {
	case sgliveStarting:
		b.wantMic = b.wantMic || mic
		if b.view.Missing != "" {
			a.showSGLiveStartNotice(sgliveWaits(b.view.Missing).notice()) // it waits for the user
		}
		return
	case sgliveOpen:
		if mic {
			a.setSGLiveMic(true)
		}
		return
	}
	setup, trouble := a.sgliveSetupNow()
	if trouble != nil {
		a.sgliveStopped(trouble)
		return
	}
	b.start++
	start, before, gone, style := b.start, b.gone, make(chan struct{}), a.sgliveStyle()
	ctx, stop := context.WithCancel(context.Background())
	b.with, b.wantMic, b.stop, b.gone = setup, mic, stop, gone
	a.showSGLive(sgliveView{Phase: sgliveStarting})
	a.showSGLiveStarting()
	a.checkSGLiveSpeech(ctx)
	go func() {
		defer close(gone)
		if before != nil {
			<-before // two bars would both work the Mac
		}
		err := a.runSGLive(ctx, start, setup, style)
		if ctx.Err() == nil {
			a.post(func() {
				if start == b.start {
					stop()
					b.process = nil
					b.runErr = err
					a.sgliveStopped(sgliveTroubleOf(err))
				}
			})
		}
	}()
}

// sgliveOpened is the bar on the screen.
func (a *app) sgliveOpened(start int, process *sglive.Run) {
	b := &a.bar
	if start != b.start {
		return
	}
	a.clearSGLiveStartNotice()
	b.process, b.stopKeys = process, ""
	a.showSGLive(sgliveView{Phase: sgliveOpen})
	if b.wantMic {
		b.wantMic = false
		a.setSGLiveMic(true)
	}
}

// setSGLiveMic turns the microphone on or off. While Voxt records for itself it
// can only go off: nobody expects it to open once that recording ends.
func (a *app) setSGLiveMic(on bool) {
	b := &a.bar
	if on == b.wantMic || on && a.sgliveHolds.held() {
		return
	}
	b.wantMic = on
	b.process.SetMic(on)
}

// sgliveMicIs is the microphone as the bar has it, also after a click there.
func (a *app) sgliveMicIs(start int, on bool) {
	b := &a.bar
	if start != b.start {
		return
	}
	if on {
		a.warmSpeech() // it unloads when it is not used
	}
	b.wantMic = on
	view := b.view
	view.Mic = on
	a.showSGLive(view)
}

// sgliveTyping is that the user starts or ends typing in the bar.
func (a *app) sgliveTyping(start int, on bool) {
	if start == a.bar.start {
		view := a.bar.view
		view.Typing = on
		a.showSGLive(view)
	}
}

// sgliveKeyPressed is SGLive's shortcut.
func (a *app) sgliveKeyPressed() {
	b := &a.bar
	switch on := !b.wantMic; {
	case b.view.Phase != sgliveOpen:
		a.openSGLive(true)
	case !hotkey.SGLiveSharesKeys(a.prefs.Features):
		a.setSGLiveMic(on)
	case on && a.sgliveHolds.held():
		b.process.StopTask() // the microphone stays off, as in setSGLiveMic
	default:
		b.wantMic = on // if it stops a task instead, the gateway says how the microphone is
		b.process.StopTaskOrSetMic(on)
	}
}

// sgliveStopPressed takes a press of the keys that the settings or the bar show as
// the ones that stop SGLive, or that did when the press was sent. If they also open
// it, sgliveKeyPressed takes the press, unless it came late or while a shortcut is
// recorded: then it can only stop.
func (a *app) sgliveStopPressed(e proto.HotkeyEventParams) bool {
	stops := e.Binding == hotkey.SGLiveStop || e.Binding == hotkey.SGLiveHold
	if keys, stopped, ok := hotkey.ParseSGLiveOpen(e.Binding); ok {
		late := e.Generation > 0 && e.Generation < a.hotkeyGen
		inSettings := keys == hotkey.SGLiveStopKeys(a.prefs.Features)
		both := inSettings && hotkey.SGLiveSharesKeys(a.prefs.Features) && !late && a.keyRec.ID == ""
		stops = !both && (stopped || inSettings || a.bar.process != nil && keys == a.bar.stopKeys)
	}
	if stops && e.Phase != proto.PhaseUp && a.bar.process != nil {
		a.bar.process.StopTask()
	}
	return stops
}

// sgliveWatchedStop are the keys that stop SGLive in the configuration for the helper; "": Esc.
func (a *app) sgliveWatchedStop(plan hotkey.Plan) string {
	for _, b := range plan.Bindings {
		if _, stops, _ := hotkey.ParseSGLiveOpen(b.ID); stops || b.ID == hotkey.SGLiveStop {
			return hotkey.SGLiveStopKeys(a.prefs.Features)
		}
	}
	return ""
}

// tellSGLiveStopKeys tells the gateway of the keys only once the helper watches them:
// the gateway ignores Esc then. While the helper watches none, it is Esc.
func (a *app) tellSGLiveStopKeys() {
	b := &a.bar
	if b.process == nil {
		return
	}
	keys := b.watchedStop
	if hotkey.SGLiveStopKeys(a.prefs.Features) == settings.DefaultCancel || !a.helperReady() || !a.hotkeys.Installed {
		keys = ""
	}
	if keys == b.stopKeys {
		return
	}
	b.stopKeys = keys
	name := ""
	if keys != "" {
		name = uitext.HotkeyText(keys)
	}
	b.process.SetStopKeys(name)
}

// stopSGLiveTask passes on an Esc that Voxt swallows as its cancel shortcut: the
// gateway does not see it, and Esc stops what SGLive does.
func (a *app) stopSGLiveTask() {
	if a.bar.process == nil || a.bar.stopKeys != "" {
		return
	}
	if chord, err := hotkey.Parse(a.prefs.Features.Cancel.Keys); err == nil && chord.Key == "Escape" {
		a.bar.process.StopTask()
	}
}

// closeSGLive closes the bar at once; its process ends in the background.
func (a *app) closeSGLive() {
	b := &a.bar
	if b.view == (sgliveView{}) {
		return
	}
	a.clearSGLiveStartNotice()
	if b.stop != nil {
		b.stop()
	}
	b.start++
	b.process, b.wantMic = nil, false
	a.showSGLive(sgliveView{})
}

// quitSGLive waits for the process and the last save before the library closes.
func (a *app) quitSGLive() {
	a.closeSGLive()
	if a.bar.gone != nil {
		<-a.bar.gone
	}
	if a.sgliveSave != nil {
		<-a.sgliveSave
	}
}

// sgliveChanged is called after a change of settings.SGLive, of a key or of the
// recognizer: a bar that runs with something else closes.
func (a *app) sgliveChanged() {
	phase := a.bar.view.Phase
	if setup, trouble := a.sgliveSetupNow(); (phase == sgliveStarting || phase == sgliveOpen) && a.prefs.Features.SGLive.On && trouble == nil && setup == a.bar.with {
		return
	}
	a.closeSGLive() // also the word of a problem that may be solved now
}

// speechMayBeReady takes back the word of a missing speech model once there is one.
func (a *app) speechMayBeReady() {
	if b := &a.bar; b.needsSpeech && b.view.Phase == sgliveClosed {
		if _, trouble := a.sgliveSetupNow(); trouble == nil || trouble.action != actionModels {
			a.closeSGLive()
		}
	}
}

// sgliveStopped shows why the bar is not there; nil: the user closed it.
func (a *app) sgliveStopped(trouble *sgliveTrouble) {
	a.clearSGLiveStartNotice()
	a.bar.needsSpeech = trouble != nil && trouble.action == actionModels
	if trouble == nil {
		a.showSGLive(sgliveView{})
		return
	}
	view := sgliveView{Problem: trouble.text, Action: trouble.action, Missing: trouble.missing}
	if trouble.failed {
		view.Phase = sgliveFailed
	}
	a.showSGLive(view)
	a.showNotice(trouble.notice())
}

func (t *sgliveTrouble) notice() sessionNotice {
	return sessionNotice{text: cmp.Or(t.short, t.text), action: t.action, hold: 2 * noticeTime}
}

func (a *app) showSGLiveStarting() {
	a.showSGLiveStartNotice(sessionNotice{text: i18n.T("SGLive is starting…"), info: true, hold: sgliveStartNoticeHold})
}

// showSGLiveStartNotice shows progress on the overlay and remembers it, so a
// later state of the bar does not clear somebody else's notice.
func (a *app) showSGLiveStartNotice(n sessionNotice) {
	if a.bar.startNotice != 0 && a.notice != nil && a.notice.seq != a.bar.startNotice {
		return
	}
	a.showNotice(n)
	a.bar.startNotice = a.noticeSeq
}

func (a *app) clearSGLiveStartNotice() {
	if a.bar.startNotice != 0 && a.notice != nil && a.notice.seq == a.bar.startNotice {
		a.closeNotice()
	}
	a.bar.startNotice = 0
}

// refreshSGLiveText updates the existing notice without restarting its timer.
// The page keeps the problem after the notice disappears.
func (a *app) refreshSGLiveText() {
	b, n := &a.bar, a.notice
	if trouble := sgliveTroubleOf(b.runErr); trouble != nil {
		b.view.Problem = trouble.text
	}
	if n == nil {
		return
	}
	text := n.text
	switch {
	case n.seq == b.startNotice && n.info:
		text = i18n.T("SGLive is starting…")
	case n.action == actionSGLiveAgain && b.view.Action == actionSGLiveAgain:
		text = b.view.Problem
	}
	if n.text != text {
		n.text = text
		a.overlayRestyle()
	}
}

func (a *app) showSGLive(view sgliveView) {
	if view.Action != actionSGLiveAgain {
		a.bar.runErr = nil
	}
	if was := a.bar.view; was != view {
		a.bar.view = view
		a.buildTrayMenu()
		a.syncHotkeys() // a card has no keys while the user types in the bar
		if was.Mic != view.Mic {
			a.sgliveMicSound(view.Mic)
		}
	}
}

// sgliveMicSound plays the start or the stop sound of a recording for SGLive's
// microphone, but not into a recording of Voxt, which has its own sounds.
func (a *app) sgliveMicSound(on bool) {
	cue := stopCue
	if on {
		cue = startCue
	}
	sound, play := a.cueTarget(cue), a.playSound
	if sound.Kind != sounds.KindNone && !a.sgliveHolds.held() {
		a.async(func() { play(sound) })
	}
}

func (a *app) logSGLive(level, message string) {
	a.logs.Append(core.LogEntry{Time: time.Now(), Level: core.Severity(level), Source: "sglive", Message: message})
}

// sgliveTroubleOf is what the user reads about the end of a run. The log has the rest.
func sgliveTroubleOf(err error) *sgliveTrouble {
	var missing sgliveMissing
	switch {
	case err == nil, errors.Is(err, sglive.ErrClosed):
		return nil
	case errors.As(err, &missing):
		return missing.trouble()
	case errors.Is(err, errSGLiveUpdated):
		return &sgliveTrouble{text: i18n.T("Voxt was updated. Quit and reopen Voxt, then open SGLive.")}
	case errors.Is(err, errSGLiveUnread):
		return &sgliveTrouble{failed: true, action: actionSGLiveAgain, text: i18n.T("SGLive did not start, because Voxt could not read which permissions it has. Try again.")}
	case errors.Is(err, errSGLiveKey):
		return &sgliveTrouble{failed: true, action: actionSGLiveAgain, text: i18n.Platform("SGLive did not start, because Voxt could not read the model's key from the Keychain.", "SGLive did not start, because Voxt could not read the model's key from Credential Manager.")}
	case errors.Is(err, sglive.ErrNotReady):
		return &sgliveTrouble{failed: true, action: actionSGLiveAgain, text: i18n.T("SGLive took too long to start. Try again.")}
	case errors.Is(err, errSGLiveWasOpen):
		return &sgliveTrouble{failed: true, action: actionSGLiveAgain, text: i18n.T("SGLive ended unexpectedly. What it was doing may be half done.")}
	}
	return &sgliveTrouble{failed: true, action: actionSGLiveAgain, text: i18n.T("SGLive could not start. The Logs page has the details.")}
}

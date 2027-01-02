package main

// The bar of the SGLive in this app: opening, closing, its shortcut and what
// ends it (docs/sglive.md). The process is in sglive_run_gateway.go, what its
// microphone hears in sglive_run_speech.go, and the check in sglive_run_check.go.

import (
	"context"
	"time"

	"github.com/hehehai/actnowkit/sounds"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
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
		stop    context.CancelFunc // ends the start or the process
		gone    chan struct{}      // closed when nothing of the last start is left
		// needsSpeech: the problem in view is that no speech model is ready.
		needsSpeech bool
		startNotice int // the starting notice's sequence; 0: none
		// saysReady: the sound of a finished start has not played yet.
		saysReady bool
		spare     sgliveSpare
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

// sgliveOpening is all that a process of the bar is started with.
type sgliveOpening struct {
	setup sgliveSetup
	style sglive.BarStyle
}

// sgliveTrouble is why the bar is not there.
type sgliveTrouble struct {
	text, action string // for the user, and the notice's button
	reason       sgliveRunReason
	missing      string // the permission
	failed       bool   // it was starting or open, and can simply start again
}

func (a *app) sgliveNow() sgliveView {
	view := a.bar.view
	switch {
	case view.Missing != "":
		view.Problem = sglivePermissionProblem(i18n.CurrentTranslator(), view)
	case view.reason != 0:
		view.Problem = view.reason.text(i18n.CurrentTranslator())
	}
	return view
}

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
			a.showSGLiveStartNotice(sglivePermissionNotice(b.view.Missing)) // it waits for the user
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
	a.sgliveSound(a.cueTarget(startCue)) // at the press, before anything that takes time
	b.saysReady = true
	b.start++
	start, before, gone, with := b.start, b.gone, make(chan struct{}), sgliveOpening{setup, a.sgliveStyle()}
	spare := a.takeSGLiveSpare(with)
	ctx, stop := context.WithCancel(context.Background())
	b.with, b.wantMic, b.stop, b.gone = setup, mic, stop, gone
	a.showSGLive(sgliveView{Phase: sgliveStarting})
	a.showSGLiveStarting()
	a.checkSGLiveSpeech(ctx)
	go func() {
		defer a.post(a.warmSGLive)
		defer close(gone)
		if spare != nil {
			defer spare.Discard() // a start can end before it uses it
		}
		if before != nil {
			<-before // two bars would both work the Mac
		}
		err := a.runSGLive(ctx, start, with, spare)
		if ctx.Err() == nil {
			a.post(func() {
				if start == b.start {
					stop()
					b.process = nil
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
	b.process = process
	a.showSGLive(sgliveView{Phase: sgliveOpen})
	if a.meetingActive() {
		process.SetRawMic(true)
	}
	if b.wantMic {
		b.wantMic = false
		a.setSGLiveMic(true)
	}
	if !b.wantMic {
		a.sgliveReady()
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
	if b.process != nil { // still starting: sgliveOpened turns it on if wantMic is
		b.process.SetMic(on)
	}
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
	a.logSGLive("debug", "SGLive says its microphone is "+onOff(on))
	b.wantMic = on
	if !on {
		b.saysReady = false // the microphone did not open
	}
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

// sgliveLostPermission starts SGLive again, which names the permission that macOS took
// away and waits for it. The microphone stays off, as the user may be back much later.
func (a *app) sgliveLostPermission(start int) {
	if start == a.bar.start && a.bar.view.Phase == sgliveOpen {
		a.closeSGLive()
		a.openSGLive(false)
	}
}

// sgliveKeyPressed is SGLive's shortcut.
func (a *app) sgliveKeyPressed() {
	b := &a.bar
	a.logSGLive("debug", "SGLive's shortcut asks for the microphone "+onOff(!b.wantMic))
	switch on := !b.wantMic; {
	case b.view.Phase != sgliveOpen:
		a.openSGLive(true)
	case on && a.sgliveHolds.held():
		b.process.StopTask() // the microphone stays off, as in setSGLiveMic
	default:
		b.wantMic = on // if it stops a task instead, the gateway says how the microphone is
		b.process.StopTaskOrSetMic(on)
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
	a.quitting = true // no spare process any more
	a.closeSGLive()
	a.dropSGLiveSpare()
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
	a.warmSGLive()
}

// speechMayBeReady takes back the word of a missing speech model once there is
// one, and has a spare process only while there is one.
func (a *app) speechMayBeReady() {
	if b := &a.bar; b.needsSpeech && b.view.Phase == sgliveClosed {
		if _, trouble := a.sgliveSetupNow(); trouble == nil || trouble.action != actionModels {
			a.closeSGLive()
		}
	}
	a.warmSGLive()
}

// sgliveStopped shows why the bar is not there; nil: the user closed it.
func (a *app) sgliveStopped(trouble *sgliveTrouble) {
	a.clearSGLiveStartNotice()
	a.bar.needsSpeech = trouble != nil && trouble.action == actionModels
	if trouble == nil {
		a.showSGLive(sgliveView{})
		return
	}
	view := sgliveView{Problem: trouble.text, Action: trouble.action, Missing: trouble.missing, reason: trouble.reason}
	if trouble.failed {
		view.Phase = sgliveFailed
	}
	a.showSGLive(view)
	a.showNotice(trouble.notice())
}

func (a *app) showSGLiveStarting() {
	a.showSGLiveStartNotice(sessionNotice{localize: sgliveStartingUp.text, info: true, wide: true, hold: sgliveStartNoticeHold})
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

func (a *app) showSGLive(view sgliveView) {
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
// microphone. The first time after a start it is the sound of a finished start.
func (a *app) sgliveMicSound(on bool) {
	switch {
	case on && a.bar.saysReady:
		a.sgliveReady()
	case on:
		a.sgliveSound(a.cueTarget(startCue))
	default:
		a.sgliveSound(a.cueTarget(stopCue))
	}
}

// sgliveReady says that SGLive has started, and can hear the user if it was
// asked to: in the bar, and with another sound than the one at the press.
func (a *app) sgliveReady() {
	b := &a.bar
	if b.saysReady {
		b.saysReady = false
		if b.process != nil {
			b.process.SayStarted()
		}
		a.sgliveSound(a.readyTarget())
	}
}

// sgliveSound plays sound, but not into a recording of Voxt, which has its own sounds.
func (a *app) sgliveSound(sound sounds.Target) {
	play := a.playSound
	if sound.Kind != sounds.KindNone && !a.sgliveHolds.held() {
		a.async(func() { play(sound) })
	}
}

// meetingTurnsSGLiveMicOff is a meeting, subtitles or a voice memo that begins.
func (a *app) meetingTurnsSGLiveMicOff() {
	if a.bar.wantMic {
		a.logSGLive("debug", "a meeting turns SGLive's microphone off")
	}
	a.setSGLiveMic(false)
}

func onOff(on bool) string {
	if on {
		return "on"
	}
	return "off"
}

func (a *app) logSGLive(level, message string) {
	a.logs.Append(core.LogEntry{Time: time.Now(), Level: core.Severity(level), Source: "sglive", Message: message})
}

package main

// Looks and planned acts for an SGLive gateway that has no screen of its own:
// what a sgliveScreen (tasks_sglive_screen.go) does through the helper. The order of
// the steps and the risk are sglive.Hand's.

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"os"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
)

const (
	// sgliveAskWait bounds one short request to the helper.
	sgliveAskWait = 2 * time.Second
	// sgliveTargetWait bounds screen.target. A page's tree can take 3 seconds to come.
	sgliveTargetWait = 6 * time.Second
	// sglivePressWait bounds one act with the helper's checks. An app may take 12 seconds to open.
	sglivePressWait = 20 * time.Second
)

// sgliveWatchState is what the rest of the app needs to know of the watch.
type sgliveWatchState struct {
	sgliveTrees     bool   // a task looks at the screen: browsers show their pages (syncTrees)
	sgliveUserInput func() // the user clicked, typed or scrolled; nil without a gateway
	sgliveUnwatched func() // the helper went away; nil without a gateway
}

// sgliveWatch is the helper's watch for the user's own input. It runs from the
// first look or act of a task until no request goes on.
type sgliveWatch struct {
	mu   sync.Mutex // one change at a time; held during the calls
	on   bool
	live atomic.Bool // else the input came, or its helper is gone: the next look or act needs a new one
}

// sglivePress is an act that waits for the user's yes.
type sglivePress struct {
	ask    harness.Ask
	answer chan bool // takes one answer without a reader
}

func (p *sglivePress) open() bool { return p != nil }

func (a *app) watchForSGLive(l *sgliveLink) {
	l.hand.Idle = func() { l.unwatch(a) }
	l.joined = func() { a.post(a.syncTaskComposing) }
	a.sgliveUnwatched = l.unwatched
	a.sgliveUserInput = func() {
		l.watch.live.Store(false)
		l.takenOver()
	}
}

// takenOver stops the task because the user clicked, typed or scrolled.
func (l *sgliveLink) takenOver() {
	l.mu.Lock()
	run := l.run
	l.mu.Unlock()
	if run != nil {
		run.stop((*sglive.Hand).UserInput)
	}
}

// unwatched follows the loss of the watch. Nobody knows what the user does until
// there is a new one, so a task that relied on it stops.
func (l *sgliveLink) unwatched() {
	if l.watch.live.Swap(false) {
		l.takenOver()
	}
}

// askHelper sends one request to the helper and decodes its result into out.
func (a *app) askHelper(ctx context.Context, method string, params, out any) error {
	raw, err := a.host.sup.Call(ctx, "", method, params, nil)
	if err != nil || out == nil {
		return err
	}
	return json.Unmarshal(raw, out)
}

// listTrees has the helper turn on the pages of the user's browsers, or leaves
// that to app enhancement again.
func (a *app) listTrees(ctx context.Context, on bool) {
	listed := make(chan struct{})
	a.post(func() {
		a.sgliveTrees = on
		a.sendTrees(func() { close(listed) })
	})
	select {
	case <-listed:
	case <-ctx.Done():
	}
}

func (l *sgliveLink) unwatch(a *app) {
	l.watch.mu.Lock()
	defer l.watch.mu.Unlock()
	if !l.watch.on || l.hand.Working() {
		return
	}
	ctx, done := context.WithTimeout(context.Background(), sgliveAskWait)
	defer done()
	// A helper that does not answer is gone, and its watch with it.
	_ = a.askHelper(ctx, proto.MethodScreenWatch, proto.ScreenWatchParams{}, nil)
	l.watch.live.Store(false)
	l.watch.on = false
	a.listTrees(ctx, false)
}

func (s *sgliveScreen) Watch(ctx context.Context) error {
	w := &s.run.link.watch
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.on && w.live.Load() {
		return nil
	}
	if !w.on {
		s.a.listTrees(ctx, true)
	}
	w.on = true // also if the call fails: it can have reached the helper
	w.live.Store(true)
	err := s.a.askHelper(ctx, proto.MethodScreenWatch, proto.ScreenWatchParams{On: true, Ignore: os.Getpid()}, nil)
	if err != nil {
		w.live.Store(false)
	}
	if !s.run.link.hand.Working() { // the request ended meanwhile, so Idle came too early
		go s.run.link.unwatch(s.a)
	}
	return screenError(err)
}

func (s *sgliveScreen) Look(ctx context.Context) (sglive.Look, error) {
	var got proto.ScreenLookResult
	if err := s.a.askHelper(ctx, proto.MethodScreenLook, proto.ScreenLookParams{Hide: os.Getpid(), Front: s.home()}, &got); err != nil {
		s.run.blocks(lookRefused(err))
		return sglive.Look{}, screenError(err)
	}
	s.run.blocks("")
	s.looked, s.app = true, got.App
	return sglive.Look(got), nil
}

// writesHere reports whether the user writes in Voxt's own window. typing: the
// keyboard is in a text field there. The
// draft of the Tasks page keeps the focus after it was sent, so only its words count.
func (a *app) writesHere(typing bool) bool {
	return a.taskComposing() || typing && a.router.Path() != tasksPath
}

func (s *sgliveScreen) Front(ctx context.Context) {
	home, back := s.home(), make(chan int, 1)
	s.a.post(func() {
		pid := 0
		if ctx.Err() == nil && isSelf(s.a.front) && !s.a.writesHere(s.a.textFocused()) {
			pid = cmp.Or(home, s.a.lastOther.PID, s.target.PID)
		}
		back <- pid
	})
	select {
	case pid := <-back:
		if pid != 0 && ctx.Err() == nil {
			activateTarget(pid) // the helper checks which window is in front
		}
	case <-ctx.Done():
	}
}

func (s *sgliveScreen) Keyboard(ctx context.Context) {
	released := make(chan struct{})
	s.a.post(func() {
		defer close(released)
		if ctx.Err() == nil && s.a.panel.keyed { // rule 4
			s.a.panel.keyed = false
			s.a.syncTaskPanel()
		}
	})
	select {
	case <-released:
	case <-ctx.Done():
	}
}

func (s *sgliveScreen) Target(ctx context.Context, act proto.ScreenTargetParams) proto.ScreenTargetResult {
	ctx, done := context.WithTimeout(ctx, sgliveTargetWait)
	defer done()
	var got proto.ScreenTargetResult
	if act.Action == proto.ScreenKey && act.View == "" {
		if act.Front = cmp.Or(s.again, s.spoken().PID); act.Front == 0 {
			return proto.ScreenTargetResult{Result: proto.ScreenFailed, Message: "Voxt does not know which app the key is for."}
		}
	}
	if err := s.a.askHelper(ctx, proto.MethodScreenTarget, act, &got); err != nil {
		return proto.ScreenTargetResult{Result: proto.ScreenFailed, Message: screenError(err).Error()}
	}
	s.run.blocks(blockedBy(got.Reason))
	return got
}

func (s *sgliveScreen) Confirm(ctx context.Context, about sglive.Question) bool {
	r, l := s.run, s.run.link
	l.mu.Lock()
	if l.run != r || ctx.Err() != nil {
		l.mu.Unlock()
		return false
	}
	l.presses++
	id := s.request + "/press/" + strconv.Itoa(l.presses)
	press := &sglivePress{answer: make(chan bool, 1), ask: harness.Ask{ID: id,
		Step: harness.Step{ID: id, Tool: screenTool, Detail: sgliveAsk(about, cmp.Or(s.app, s.spoken().Name)), Started: time.Now()}}}
	r.press = press
	r.showAsk()
	r.touch()
	l.mu.Unlock()
	select {
	case yes := <-press.answer:
		return yes
	case <-ctx.Done():
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if r.press == press {
		r.press = nil
		if r.snap.State == harness.Asking {
			r.showAsk()
			r.touch()
		}
	}
	return false
}

func (s *sgliveScreen) Press(ctx context.Context, target string) sglive.Result {
	return maybeDone(&s.did.acts, func() sglive.Result { return s.press(ctx, target) })
}

func (s *sgliveScreen) press(ctx context.Context, target string) sglive.Result {
	if ctx.Err() != nil {
		return sglive.Result{Result: sglive.Refused}
	}
	ctx, done := context.WithTimeout(ctx, sglivePressWait)
	defer done()
	var got proto.ScreenActResult
	err := s.a.askHelper(ctx, proto.MethodScreenAct, proto.ScreenActParams{Target: target}, &got)
	var refused *proto.Error
	if errors.As(err, &refused) && refused.Code == proto.CodeBadRequest {
		s.run.link.unwatched() // the helper's watch can have ended by itself
	}
	if got.Reason == proto.ScreenSystemPrompt {
		s.run.blocks(reasonSGLivePrompt) // no look follows a spoken key
	}
	return pressed(got, err)
}

// pressed says what screen.act came to. Without an answer of the helper, the
// press may have gone out.
func pressed(got proto.ScreenActResult, err error) sglive.Result {
	var refused *proto.Error
	switch {
	case errors.As(err, &refused):
		return sglive.Result{Result: sglive.Failed, Message: screenError(err).Error()}
	case err != nil:
		return sglive.Result{Result: sglive.Unsure, Message: "Voxt lost track of the action. It may have worked."}
	case got.Result == proto.ScreenRefused && got.Reason == proto.ScreenUserInput:
		return sglive.Result{Result: sglive.Refused, Reason: sglive.UserInput, Message: "The user took over the mouse or the keyboard."}
	case got.Result == proto.ScreenRefused: // after a stop, the Hand says so instead
		return sglive.Result{Result: sglive.Failed, Message: "The action took too long and was not done."}
	}
	return sglive.Result{Result: got.Result, Message: got.Message, Change: got.Change, Checked: got.Checked}
}

// lookRefused says whether err is about what is in front, which the user can change.
func lookRefused(err error) harness.Reason {
	var refused *proto.Error
	if !errors.As(err, &refused) {
		return ""
	}
	var data struct {
		Reason string `json:"reason"`
	}
	_ = json.Unmarshal(refused.Data, &data) // without it, the card has the general words
	return blockedBy(data.Reason)
}

// blockedBy is the card's reason for one of the helper's, or "".
func blockedBy(reason string) harness.Reason {
	switch reason {
	case proto.ScreenAnotherApp:
		return reasonSGLiveMoved
	case proto.ScreenSystemPrompt:
		return reasonSGLivePrompt
	}
	return ""
}

// screenError is err as a sentence for the gateway's model.
func screenError(err error) error {
	if err == nil {
		return nil
	}
	var refused *proto.Error
	if !errors.As(err, &refused) {
		return errors.New("The screen did not answer.")
	}
	if refused.Code == proto.CodePermissionDenied {
		var data struct {
			Permission string `json:"permission"`
		}
		_ = json.Unmarshal(refused.Data, &data) // without it, the sentence is about Accessibility
		if data.Permission == proto.PermissionScreenRecording {
			return errors.New("Voxt has no Screen Recording permission.")
		}
		return errors.New("Voxt has no Accessibility permission.")
	}
	return errors.New(refused.Message)
}

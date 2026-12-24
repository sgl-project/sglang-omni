package main

// An experiment, off by default: with VOXTNEW_SGLIVE set to the address of an
// SGLive gateway (docs/sglive.md), a task is a request to that gateway
// instead of a DeepSeek Harness conversation. Speech, the draft, the card,
// the confirmation and Stop stay those of any task.

import (
	"context"
	"crypto/rand"
	"errors"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
)

const (
	sgliveEnv = "VOXTNEW_SGLIVE"
	// screenTool is the harness.Step.Tool of an action on the screen.
	screenTool = "screen"
	// sgliveStopWait is how long the gateway has to confirm a stop.
	sgliveStopWait = 5 * time.Second
	// sgliveDraftHold is how long a draft holds the task after its last change.
	sgliveDraftHold = 30 * time.Second

	// sgliveUploadShown is how long the card says at least that a screenshot is
	// being sent. Some take only a few milliseconds.
	sgliveUploadShown = time.Second

	// sgliveNoAnswer is the reply to a question that the user does not answer.
	// The model reads it.
	sgliveNoAnswer = "I do not want to answer that. Do what you can without it."

	reasonSGLiveAway   harness.Reason = "sglive-away"   // no connection, or it broke
	reasonSGLiveOld    harness.Reason = "sglive-old"    // the gateway is older than Voxt needs
	reasonSGLiveInUse  harness.Reason = "sglive-in-use" // another client has its desktop
	reasonSGLiveModel  harness.Reason = "sglive-model"  // the gateway did not reach its model
	reasonSGLiveScreen harness.Reason = "sglive-screen" // it could not read or use the screen
	reasonSGLiveError  harness.Reason = "sglive-error"  // any other error of the gateway
)

// errSGLiveConfirming refuses words while an action waits for a yes or no: they
// would decline it unasked.
var errSGLiveConfirming = errors.New("sglive: answer the confirmation first")

type sgliveState struct {
	// tellComposing tells the gateway whether the user speaks or writes to a
	// task; nil without a gateway.
	tellComposing func(on bool)
	heldDraft     string    // the draft at its last change
	draftChanged  time.Time // zero after the user left the draft
	// sgliveTypes reports whether the gateway has no screen of its own, so that
	// Voxt types for it; nil without a gateway.
	sgliveTypes func() bool
	// sgliveSends reports whether a screenshot is on its way to a model, for the
	// card of the task that spoke last; nil without a gateway.
	sgliveSends      func(taskRun) bool
	sgliveWatchState // tasks_sglive_press.go
}

func (a *app) useSGLive(endpoint string) {
	link := &sgliveLink{endpoint: endpoint, turned: func(snap harness.Snapshot) {
		a.post(func() { a.speakAnswer(snap) })
	}}
	a.watchForSGLive(link)
	a.onSession = append(a.onSession, a.silenceForRecording)
	a.afterSession = append(a.afterSession, func(_, _ session.Snapshot) { a.syncTaskComposing() })
	a.tasks.sglive, a.tellComposing, a.sgliveTypes, a.sgliveSends = true, link.compose, link.typesHere, link.sends
	a.findHarness = func() (string, error) { return "sglive", nil }
	a.newTaskRun = func(cfg harness.Config) taskRun {
		return &sgliveRun{link: link, changes: make(chan struct{}, 1), snap: harness.Snapshot{ID: cfg.ID, State: harness.Waiting}}
	}
}

// taskComposing reports whether the user speaks, or writes to a task: from the
// start of the recording until the draft is sent, thrown away or left alone.
//
// Note (Jiaxin Deng): a dictation counts too. A click meanwhile could move the
// field that its text goes to.
func (a *app) taskComposing() bool {
	return a.sess.State.Live() ||
		strings.TrimSpace(a.tasksUI.draft) != "" && a.now().Sub(a.draftChanged) < sgliveDraftHold
}

// taskPaused reports whether the gateway holds item's task for the user's words.
func (a *app) taskPaused(item *taskItem) bool {
	return a.tellComposing != nil && item.snap.State == harness.Working && a.taskComposing()
}

// syncTaskComposing runs after each change of the draft or the recording.
func (a *app) syncTaskComposing() {
	if a.tellComposing == nil {
		return
	}
	if a.tasksUI.draft != a.heldDraft {
		a.heldDraft, a.draftChanged = a.tasksUI.draft, a.now()
		a.later(sgliveDraftHold, a.syncTaskComposing)
	}
	a.tellComposing(a.taskComposing())
}

// leaveTaskDraft lets the task go on when the keyboard leaves the draft, which
// stays. The next change holds the task again.
func (a *app) leaveTaskDraft() {
	a.draftChanged = time.Time{}
	a.syncTaskComposing()
}

// sgliveLink is the one connection all tasks share: the gateway accepts one
// client on the desktop, works on one request, and forgets the conversation
// when the client leaves.
type sgliveLink struct {
	endpoint string
	turned   func(harness.Snapshot) // a task took words, or ended; called with mu held
	wire     sync.Mutex             // keeps dialing and messages in order; taken before mu

	mu        sync.Mutex // guards the rest, and every run
	client    *sglive.Client
	run       *sgliveRun // the task that spoke last
	composing bool       // the user speaks or writes
	told      bool       // what the gateway knows of composing
	queued    int        // texts and stops on their way to the gateway
	types     bool       // the gateway of the last connection has no screen of its own

	uploads   map[int]bool // the screenshots on their way to a model, by id
	uploading time.Time    // when the last of them started

	hand    sglive.Hand // acts here for a gateway that has no screen of its own
	watch   sgliveWatch
	presses int // the clicks that asked the user so far
}

// sgliveRun is one task's view of the gateway: a taskRun.
type sgliveRun struct {
	link    *sgliveLink
	changes chan struct{}
	snap    harness.Snapshot
	turn    sglive.Turn
	screen  sgliveScreen // where the next words were said
	press   *sglivePress // the click that waits for the user's yes
	replied sgliveScreen // where the user was at the last answer; needs link.mu
}

func (r *sgliveRun) Start()                               {}
func (r *sgliveRun) InUse() bool                          { return false }
func (r *sgliveRun) Services() ([]harness.Service, error) { return nil, nil }
func (r *sgliveRun) StopService(harness.Service) error    { return nil }
func (r *sgliveRun) Changes() <-chan struct{}             { return r.changes }

func (r *sgliveRun) Snapshot() harness.Snapshot {
	r.link.mu.Lock()
	defer r.link.mu.Unlock()
	return r.snap
}

// SayWithBackup sends words as a request, which replaces the running one. The
// selected text stays here: the gateway sees the screen, and would obey a
// stop word in it.
func (r *sgliveRun) SayWithBackup(words, _, _ string) error {
	l := r.link
	l.mu.Lock()
	defer l.mu.Unlock()
	if r.snap.State == harness.Stopping {
		return harness.ErrStopping
	}
	other := l.run
	if other != nil && other.snap.State == harness.Asking && (other.press.open() || other.turn.Ask.Confirms()) {
		return errSGLiveConfirming
	}
	replaces := other != nil && other != r && other.snap.State.Busy()
	if replaces {
		l.hand.Stop()
		other.finish(harness.Stopped)
	}
	if r.snap.State.Busy() {
		r.snap.Words = append(slices.Clip(r.snap.Words), words)
	} else {
		r.snap = harness.Snapshot{ID: r.snap.ID, State: harness.Working, Words: []string{words}, Started: time.Now()}
		r.turn = sglive.Turn{}
	}
	id := rand.Text()
	r.turn.Sent(id)
	screen := r.screen
	screen.run, screen.request = r, id
	l.hand.Begin(id, &screen)
	l.run = r
	l.queued++
	l.turned(r.snap)
	r.touch()
	go l.send(r, id, words, screen.target.Name, replaces)
	return nil
}

// send sends r's words. replaces: another card, which says that it stopped, may
// still have a task, so that one stops first, whatever comes of the words.
func (l *sgliveLink) send(r *sgliveRun, id, words, app string, replaces bool) {
	l.wire.Lock()
	defer l.wire.Unlock()
	defer l.sent()
	client, err := l.connect()
	l.mu.Lock()
	wanted := l.run == r && r.snap.State.Busy() && r.snap.State != harness.Stopping && r.turn.Live(id)
	if wanted && err != nil {
		r.fail(sgliveDialReason(err), err)
	}
	l.mu.Unlock()
	if err != nil {
		l.hand.Ended(id) // no gateway will say so
		return
	}
	if replaces {
		err = client.Stop(context.Background())
	}
	if wanted && err == nil {
		err = client.SendText(context.Background(), id, words, app)
	}
	if err != nil {
		l.drop(client, reasonSGLiveAway, err)
	} else if !wanted { // stopped or replaced before it was sent
		l.take(client, sglive.Event{Type: "ended", Request: id})
	}
}

// sent follows a text or a stop. It needs wire.
func (l *sgliveLink) sent() {
	l.mu.Lock()
	l.queued--
	l.mu.Unlock()
	l.syncComposing()
}

// compose tells the gateway whether the user speaks or writes. The running task
// does nothing meanwhile.
func (l *sgliveLink) compose(on bool) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.composing == on {
		return
	}
	l.composing = on
	if on {
		l.hand.Composing(true)
	}
	go func() {
		l.wire.Lock()
		defer l.wire.Unlock()
		l.syncComposing()
	}()
}

// syncComposing needs wire. The end of composing waits for the words and the
// stop on their way: before them, the old task would act once more.
func (l *sgliveLink) syncComposing() {
	l.mu.Lock()
	client, on := l.client, l.composing
	if !on && l.queued == 0 {
		l.hand.Composing(false)
	}
	if client == nil || l.told == on || !on && l.queued > 0 {
		l.mu.Unlock()
		return
	}
	l.told = on
	l.mu.Unlock()
	if err := client.Composing(context.Background(), on); err != nil {
		l.drop(client, reasonSGLiveAway, err)
	}
}

// connect needs wire.
func (l *sgliveLink) connect() (*sglive.Client, error) {
	l.mu.Lock()
	client := l.client
	l.mu.Unlock()
	if client != nil {
		return client, nil
	}
	client, err := sglive.Dial(context.Background(), l.endpoint, true)
	if err != nil {
		return nil, err
	}
	l.mu.Lock()
	l.client, l.told, l.types = client, false, client.Calls()
	l.mu.Unlock()
	go l.read(client)
	return client, nil
}

func (l *sgliveLink) typesHere() bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.types
}

func (l *sgliveLink) read(client *sglive.Client) {
	for e := range client.Events() {
		l.take(client, e)
	}
	l.drop(client, reasonSGLiveAway, client.Err())
}

func (l *sgliveLink) take(client *sglive.Client, e sglive.Event) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.client == client {
		switch e.Type {
		case "call":
			l.hand.Call(e, func(output any) { l.answer(client, e.CallID, output) })
		case "ended":
			l.hand.Ended(e.Request)
		case "screen_upload":
			l.upload(e)
		}
	}
	if l.client == client && l.run != nil && l.run.snap.State.Busy() {
		l.run.take(e)
	}
}

// upload follows the screenshots on their way. It needs mu.
func (l *sgliveLink) upload(e sglive.Event) {
	if e.State == "start" {
		if l.uploads == nil {
			l.uploads = map[int]bool{}
		}
		l.uploads[e.ID], l.uploading = true, time.Now()
	} else {
		delete(l.uploads, e.ID)
	}
	l.showUploads()
}

// showUploads updates the card now, and again when the mark may go. It needs mu.
func (l *sgliveLink) showUploads() {
	if l.run == nil {
		return
	}
	l.run.touch()
	if len(l.uploads) == 0 {
		time.AfterFunc(time.Until(l.uploading.Add(sgliveUploadShown)), l.run.touch)
	}
}

// sends reports whether run's card says that a screenshot is being sent.
func (l *sgliveLink) sends(run taskRun) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.run != nil && run == taskRun(l.run) && (len(l.uploads) > 0 || time.Since(l.uploading) < sgliveUploadShown)
}

// answer sends what a call came to. An act refused for the user's words is done
// again once they end, so the gateway hears first that they began.
func (l *sgliveLink) answer(client *sglive.Client, callID string, output any) {
	l.reply(client, func(client *sglive.Client) error {
		l.syncComposing()
		return client.CallResult(context.Background(), callID, output)
	})
}

// drop ends a connection; the task that still works then failed.
func (l *sgliveLink) drop(client *sglive.Client, reason harness.Reason, err error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.client != client {
		return
	}
	l.client = nil
	clear(l.uploads) // no end follows
	l.showUploads()
	l.hand.Stop()
	_ = client.Close() // the reason is err
	if l.run != nil && l.run.snap.State.Busy() {
		l.run.fail(reason, err)
	}
}

func (r *sgliveRun) Stop() { r.stop((*sglive.Hand).Stop) }

// stop ends the task. acts says to the Hand why.
func (r *sgliveRun) stop(acts func(*sglive.Hand)) {
	l := r.link
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.run != r || !r.snap.State.Busy() || r.snap.State == harness.Stopping {
		return
	}
	acts(&l.hand)
	if l.client == nil { // nothing was sent
		r.finish(harness.Stopped)
		return
	}
	r.snap.State, r.snap.Asks = harness.Stopping, nil
	r.touch()
	client, started := l.client, r.snap.Started
	l.queued++
	go func() {
		l.wire.Lock()
		err := client.Stop(context.Background())
		l.sent()
		l.wire.Unlock()
		if err != nil {
			l.drop(client, harness.ReasonStop, err)
			return
		}
		time.Sleep(sgliveStopWait)
		l.mu.Lock()
		waits := l.run == r && r.snap.State == harness.Stopping && r.snap.Started.Equal(started)
		l.mu.Unlock()
		if waits { // a gateway on the desktop stops when its client leaves
			l.drop(client, harness.ReasonStop, errors.New("the gateway did not confirm the stop"))
		}
	}()
}

// Allow answers the open confirmation, once.
func (r *sgliveRun) Allow(ask string, yes bool) error {
	l := r.link
	l.mu.Lock()
	defer l.mu.Unlock()
	if r.asks(ask) && r.press.open() {
		r.press.answer <- yes
		r.press = nil
		r.showAsk()
		r.touch()
		return nil
	}
	if !r.asks(ask) || !r.turn.Ask.Confirms() {
		return harness.ErrNoAsk
	}
	id := r.turn.Ask.ID
	r.turn.Ask = sglive.Ask{}
	r.showAsk()
	r.touch()
	go l.reply(l.client, func(client *sglive.Client) error { return client.Confirm(context.Background(), id, yes) })
	return nil
}

// Answer answers the open question. It stays on the card until the gateway says
// that it has the answer.
func (r *sgliveRun) Answer(ask string, answers map[string]string) error {
	l := r.link
	l.mu.Lock()
	defer l.mu.Unlock()
	if !r.asks(ask) || !r.turn.Ask.Question {
		return harness.ErrNoAsk
	}
	id, text := r.turn.Ask.ID, sgliveNoAnswer
	if answers != nil {
		if text = answers[ask]; text == "" {
			return harness.ErrNoAsk
		}
	}
	request := rand.Text()
	r.turn.Answered(request)
	r.replied = r.screen
	go l.reply(l.client, func(client *sglive.Client) error {
		return client.Answer(context.Background(), id, request, text)
	})
	return nil
}

// asks reports whether ask is what the card shows now. It needs link.mu.
func (r *sgliveRun) asks(ask string) bool {
	return r.link.run == r && r.link.client != nil && len(r.snap.Asks) > 0 && r.snap.Asks[0].ID == ask
}

func (l *sgliveLink) reply(client *sglive.Client, send func(*sglive.Client) error) {
	l.wire.Lock()
	defer l.wire.Unlock()
	if err := send(client); err != nil {
		l.drop(client, reasonSGLiveAway, err)
	}
}

// Close stops the task and leaves the gateway, when no later task took over.
func (r *sgliveRun) Close() {
	l := r.link
	l.wire.Lock()
	defer l.wire.Unlock()
	l.mu.Lock()
	client, busy := l.client, r.snap.State.Busy()
	if l.run != r {
		l.mu.Unlock()
		return
	}
	l.run, l.client = nil, nil
	clear(l.uploads)
	l.hand.Stop()
	if busy {
		r.finish(harness.Stopped)
	}
	l.mu.Unlock()
	if client == nil {
		return
	}
	if busy { // a gateway in its own browser would work on
		_ = client.Stop(context.Background()) // the connection ends either way
	}
	_ = client.Close()
}

func (r *sgliveRun) fail(reason harness.Reason, err error) {
	r.snap.Reason, r.snap.Err = reason, err
	r.finish(harness.Failed)
}

func (r *sgliveRun) finish(state harness.State) {
	r.snap.State, r.snap.Asks, r.snap.Ended = state, nil, time.Now()
	r.link.turned(r.snap)
	r.touch()
}

func (r *sgliveRun) touch() {
	select {
	case r.changes <- struct{}{}:
	default: // the reader takes the newest Snapshot
	}
}

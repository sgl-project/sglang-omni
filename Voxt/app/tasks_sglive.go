package main

// An experiment, off by default: with VOXTNEW_SGLIVE set to the address of an
// SGLive gateway (docs/sglive.md), a task is a request to that gateway
// instead of a DeepSeek Harness conversation. Speech, the draft, the card,
// the confirmation and Stop stay those of any task.

import (
	"context"
	"errors"
	"slices"
	"strconv"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
)

const (
	sgliveEnv = "VOXTNEW_SGLIVE"
	// screenTool is the harness.Step.Tool of an action on the screen.
	screenTool = "screen"
	// sgliveStopWait is how long the gateway has to confirm a stop.
	sgliveStopWait = 5 * time.Second

	reasonSGLiveAway  harness.Reason = "sglive-away"  // no connection, or it broke
	reasonSGLiveError harness.Reason = "sglive-error" // the gateway's own error
)

func (a *app) useSGLive(endpoint string) {
	link := &sgliveLink{endpoint: endpoint, turned: func(snap harness.Snapshot) {
		a.post(func() { a.speakAnswer(snap) })
	}}
	a.onSession = append(a.onSession, a.silenceForRecording)
	a.tasks.sglive = true
	a.findHarness = func() (string, error) { return "sglive", nil }
	a.newTaskRun = func(cfg harness.Config) taskRun {
		return &sgliveRun{link: link, changes: make(chan struct{}, 1), snap: harness.Snapshot{ID: cfg.ID, State: harness.Waiting}}
	}
}

// sgliveLink is the one connection all tasks share: the gateway accepts one
// client on the desktop, works on one request, and forgets the conversation
// when the client leaves.
type sgliveLink struct {
	endpoint string
	turned   func(harness.Snapshot) // a task took words, or ended; called with mu held
	wire     sync.Mutex             // keeps dialing and messages in order; taken before mu

	mu      sync.Mutex // guards the rest, and every run
	client  *sglive.Client
	run     *sgliveRun // the task that spoke last
	request int        // its sglive.State.Request, 0 until the words are sent
	// replaces: the gateway may still work for another card, which already says
	// that it stopped.
	replaces bool
}

// sgliveRun is one task's view of the gateway: a taskRun.
type sgliveRun struct {
	link    *sgliveLink
	changes chan struct{}
	snap    harness.Snapshot
	turn    int
}

func (r *sgliveRun) Start()                                 {}
func (r *sgliveRun) InUse() bool                            { return false }
func (r *sgliveRun) Services() ([]harness.Service, error)   { return nil, nil }
func (r *sgliveRun) StopService(harness.Service) error      { return nil }
func (r *sgliveRun) Answer(string, map[string]string) error { return harness.ErrNoAsk }
func (r *sgliveRun) Changes() <-chan struct{}               { return r.changes }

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
	if other := l.run; other != nil && other.snap.State == harness.Asking {
		return sglive.ErrConfirming
	} else if other != nil && other != r && other.snap.State.Busy() {
		other.finish(harness.Stopped)
		l.replaces = true
	}
	if r.snap.State.Busy() {
		r.snap.Words = append(slices.Clip(r.snap.Words), words)
	} else {
		r.snap = harness.Snapshot{ID: r.snap.ID, State: harness.Working, Words: []string{words}, Started: time.Now()}
	}
	r.turn++
	l.run, l.request = r, 0
	l.turned(r.snap)
	r.touch()
	go l.send(r, r.turn, words)
	return nil
}

func (l *sgliveLink) send(r *sgliveRun, turn int, words string) {
	l.wire.Lock()
	defer l.wire.Unlock()
	client, err := l.connect()
	l.mu.Lock()
	if l.run != r || r.turn != turn || r.snap.State != harness.Working {
		l.mu.Unlock()
		return // stopped or replaced before it was sent
	}
	if err != nil {
		r.fail(reasonSGLiveAway, err)
		l.mu.Unlock()
		return
	}
	l.request = client.State().Request + 1
	l.mu.Unlock()
	if err := client.SendText(context.Background(), words); err != nil {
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
	client, err := sglive.Dial(context.Background(), l.endpoint)
	if err != nil {
		return nil, err
	}
	l.mu.Lock()
	l.client = client
	l.mu.Unlock()
	go l.read(client)
	return client, nil
}

func (l *sgliveLink) read(client *sglive.Client) {
	for u := range client.Updates() {
		l.take(client, u)
	}
	l.drop(client, reasonSGLiveAway, client.Err())
}

func (l *sgliveLink) take(client *sglive.Client, u sglive.Update) {
	l.mu.Lock()
	defer l.mu.Unlock()
	// An event from before the newest request belongs to an earlier task.
	if l.client != client || l.run == nil || u.State.Request != l.request || !l.run.snap.State.Busy() {
		return
	}
	if l.replaces && u.Resumed { // for the other card
		u.Ended, u.Resumed = true, false
		go l.stopReplaced(client, l.run, l.run.turn)
	} else if u.State.Phase != sglive.Routing {
		if l.replaces { // the other card's result
			u.State.Before = nil
		}
		l.replaces = false
	}
	l.run.take(u)
}

// stopReplaced stops the task of a card that says it stopped, unless r already
// has a newer request, which replaces that task or comes back here.
func (l *sgliveLink) stopReplaced(client *sglive.Client, r *sgliveRun, turn int) {
	l.wire.Lock()
	defer l.wire.Unlock()
	l.mu.Lock()
	current := l.run == r && r.turn == turn
	if current {
		l.replaces = false
	}
	l.mu.Unlock()
	if !current {
		return
	}
	if err := client.Stop(context.Background()); err != nil {
		l.drop(client, reasonSGLiveAway, err)
	}
}

// drop ends a connection; the task that still works then failed.
func (l *sgliveLink) drop(client *sglive.Client, reason harness.Reason, err error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.client != client {
		return
	}
	l.client, l.replaces = nil, false
	_ = client.Close() // the reason is err
	if l.run != nil && l.run.snap.State.Busy() {
		l.run.fail(reason, err)
	}
}

func (r *sgliveRun) Stop() {
	l := r.link
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.run != r || !r.snap.State.Busy() || r.snap.State == harness.Stopping {
		return
	}
	if l.request == 0 || l.client == nil {
		r.finish(harness.Stopped)
		return
	}
	r.snap.State, r.snap.Asks = harness.Stopping, nil
	r.touch()
	client, turn := l.client, r.turn
	go func() {
		l.wire.Lock()
		err := client.Stop(context.Background())
		l.wire.Unlock()
		if err != nil {
			l.drop(client, harness.ReasonStop, err)
			return
		}
		time.Sleep(sgliveStopWait)
		l.mu.Lock()
		waits := l.run == r && r.turn == turn && r.snap.State == harness.Stopping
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
	if l.run != r || l.client == nil || len(r.snap.Asks) == 0 || r.snap.Asks[0].ID != ask {
		return harness.ErrNoAsk
	}
	id, err := strconv.Atoi(ask)
	if err != nil {
		return err
	}
	r.snap.State, r.snap.Asks = harness.Working, nil
	r.touch()
	client := l.client
	go func() {
		l.wire.Lock()
		defer l.wire.Unlock()
		if err := client.Confirm(context.Background(), id, yes); err != nil && err != sglive.ErrNotConfirming {
			l.drop(client, reasonSGLiveAway, err)
		}
	}()
	return nil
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

// take moves the task on by one event of its request. It needs link.mu.
func (r *sgliveRun) take(u sglive.Update) {
	e, now := u.Event, time.Now()
	// While the request is being routed, these are the replaced task's.
	own := u.Ended || u.State.Phase != sglive.Routing
	step := harness.Step{ID: strconv.Itoa(len(r.snap.Steps) + 1), Tool: screenTool, Detail: e.ActionText(), Done: true, Started: now}
	switch {
	case !own:
		return
	case e.Type == "action":
		step.Failed = e.Status == "failed"
		r.snap.Steps = append(slices.Clip(r.snap.Steps), step)
	case e.Type == "declined":
		step.Denied = true
		r.snap.Steps = append(slices.Clip(r.snap.Steps), step)
	case u.Resumed || u.State.Before != nil:
		r.snap.Said = append(slices.Clip(r.snap.Said), harness.Said{Text: refusal(e), At: now, Reply: true})
	}
	// Also after a follow-up that did not start: the question was asked meanwhile.
	if u.State.Phase == sglive.Confirming && (e.Type == "confirm_request" || u.Resumed) && r.snap.State == harness.Working {
		step.Done, step.Detail = false, u.State.ConfirmText
		r.snap.State = harness.Asking
		r.snap.Asks = []harness.Ask{{ID: strconv.Itoa(u.State.ConfirmID), Step: step}}
	}
	if !u.Ended {
		r.touch()
		return
	}
	if u.State.Before != nil { // the task ended while its follow-up was routed
		e = *u.State.Before
	}
	switch e.Type {
	case "error":
		r.fail(reasonSGLiveError, errors.New(e.Message))
	case "stopped", "declined":
		r.finish(harness.Stopped)
	case "ignored":
		r.snap.Result = refusal(e)
		r.finish(harness.Waiting)
	default:
		r.snap.Result = e.Answer
		r.finish(harness.Waiting)
	}
}

// refusal says why a request did not start.
func refusal(e sglive.Event) string {
	if e.Type == "error" {
		return i18n.T("SGLive could not do this request.") + " " + e.Message
	}
	return i18n.T("SGLive did not take this as a request.")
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

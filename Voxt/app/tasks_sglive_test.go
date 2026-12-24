package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive/sglivetest"
)

// sgliveEndpoint plays a recording of the real gateway, or is that gateway
// itself when VOXTNEW_SGLIVE is set (docs/sglive.md).
func sgliveEndpoint(t *testing.T, recording string) string {
	t.Helper()
	if endpoint := os.Getenv(sgliveEnv); endpoint != "" {
		return endpoint
	}
	return sglivetest.Serve(t, sglivetest.Lines(t, filepath.Join("internal", "sglive", "testdata", recording+".txt")))
}

// speakToSGLive presses the task shortcut, says words, and sends the draft.
func speakToSGLive(t *testing.T, endpoint, words string, options ...string) (*sessionApp, *taskItem) {
	t.Helper()
	_, keys, _ := fileSetup(t, words, &fakeChat{text: words})
	a := newSessionApp(t, strings.Join(append(options, helpertest.Opt("selection", "please stop here"), script(t, hotkeyLine(0, hotkey.Task, proto.PhaseTrigger))), ","), func(s *settings.Settings) {
		s.Audio.Sounds = false
		s.Features.Task = settings.Hotkey{Keys: "RightShift", Trigger: settings.TriggerTap}
		s.Features.TasksOn, s.Features.TaskTold = true, true
	}, keys)
	a.homeDir = t.TempDir()
	a.useSGLive(endpoint)
	a.pump("the recording", func() bool { return a.sess.State == session.Recording })
	a.speak()
	a.hotkeyFired(proto.HotkeyEventParams{Binding: hotkey.FinishID, Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap})
	a.pump("the draft", func() bool { return a.tasksUI.draft == words })
	a.sendTask()
	a.pump("the task", func() bool { return len(a.tasks.items) == 1 })
	return a, a.tasks.items[0]
}

func sgliveCard(a *sessionApp, item *taskItem) taskViewState {
	return buildTaskViewState(i18n.CurrentTranslator(), a.taskInput(item, time.Now()))
}

// TestSGLiveSendGivesTheFrontBack: a click on Send leaves VoxtNew in front, and
// the gateway acts in the app in front. A user who went elsewhere stays there.
func TestSGLiveSendGivesTheFrontBack(t *testing.T) {
	front, activate := frontmostPID, activateTarget
	t.Cleanup(func() { frontmostPID, activateTarget = front, activate })
	for _, c := range []struct {
		name  string
		front int
		back  bool
	}{{"the card is in front", os.Getpid(), true}, {"another app is in front", 77, false}} {
		t.Run(c.name, func(t *testing.T) {
			var got atomic.Int64
			frontmostPID = func() int { return c.front }
			activateTarget = func(pid int) (bool, time.Duration) { got.Store(int64(pid)); return true, 0 }
			a, item := speakToSGLive(t, sgliveEndpoint(t, "declined"), "send the form")
			a.pump("the confirmation", func() bool { return item.snap.State == harness.Asking })
			a.replyTask(item.id, sgliveCard(a, item).Asks[0].ID, false)
			a.pump("the end", func() bool { return !item.snap.State.Busy() })
			want := 0
			if c.back {
				want = item.target.PID
			}
			if item.target.PID == 0 || got.Load() != int64(want) {
				t.Fatalf("activated %d, want %d; the user spoke in %d", got.Load(), want, item.target.PID)
			}
		})
	}
}

// TestSGLiveSpokenRequest: one spoken sentence reaches the gateway, the card
// asks before the form is sent, Allow lets the gateway act, and the card shows
// the action and the answer.
func TestSGLiveSpokenRequest(t *testing.T) {
	a, item := speakToSGLive(t, sgliveEndpoint(t, "confirmed"), "send the form")
	a.pump("the confirmation", func() bool { return item.snap.State == harness.Asking })
	card := sgliveCard(a, item)
	if len(card.Asks) != 1 || card.Asks[0].Command != "click Submit" || card.Asks[0].Sentence != "It wants to do this on the screen" || len(card.Details) != 0 {
		t.Fatalf("asks %+v, details %q", card.Asks, card.Details)
	}
	if item.before != nil {
		t.Fatal("a snapshot of the task folder takes the files and Undo from a task that works there at the same time")
	}
	a.replyTask(item.id, card.Asks[0].ID, true)
	a.pump("the end", func() bool { return !item.snap.State.Busy() })
	card = sgliveCard(a, item)
	if item.snap.State != harness.Waiting || item.snap.Result != "Sent." || !slices.Equal(card.Details, []string{"click Submit"}) || card.Status != "Result ready" || card.Note != "" {
		t.Fatalf("state %s, result %q, details %q, status %q", item.snap.State, item.snap.Result, card.Details, card.Status)
	}
}

// TestSGLiveAskShowsTheAction: what it would press is on the card without a click.
func TestSGLiveAskShowsTheAction(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	item := send(t, a, tt, "tidy up")
	tt = openListedTask(t, a, tt, item)
	change(a, item, func(s *harness.Snapshot) {
		s.State, s.Asks = harness.Asking, []harness.Ask{{ID: "1", Step: harness.Step{ID: "1", Tool: screenTool, Detail: "click Delete draft"}}}
	})
	if frames(tt); !has(tt, "click Delete draft") {
		t.Errorf("the action: %q", tt.Texts())
	}
}

func TestSGLiveDenied(t *testing.T) {
	a, item := speakToSGLive(t, sgliveEndpoint(t, "declined"), "send the form")
	a.pump("the confirmation", func() bool { return item.snap.State == harness.Asking })
	a.replyTask(item.id, item.snap.Asks[0].ID, false)
	a.pump("the end", func() bool { return !item.snap.State.Busy() })
	if card := sgliveCard(a, item); item.snap.State != harness.Stopped || !slices.Equal(card.Details, []string{"Denied: click Submit"}) {
		t.Fatalf("state %s, details %q", item.snap.State, card.Details)
	}
}

func TestSGLiveStop(t *testing.T) {
	a, item := speakToSGLive(t, sgliveEndpoint(t, "stopped"), "start the long job")
	a.pump("an action", func() bool { return len(item.snap.Steps) > 0 })
	a.stopTask(item.id)
	a.pump("the stop", func() bool { return item.snap.State == harness.Stopped })
}

// The gateway turns dictation off after the stop, which is not an answer.
func TestSGLiveStopWhileItTypesDictation(t *testing.T) {
	if os.Getenv(sgliveEnv) != "" {
		t.Skip("a real gateway has typed the words before the stop arrives")
	}
	a, item := speakToSGLive(t, sgliveEndpoint(t, "dictation_stopped"), "开始听写，今天天气不错")
	link := item.run.(*sgliveRun).link
	a.pump("the words to go out", func() bool {
		link.mu.Lock()
		defer link.mu.Unlock()
		return link.client != nil && link.queued == 0
	})
	a.stopTask(item.id)
	a.pump("the end", func() bool { return !item.snap.State.Busy() })
	if item.snap.State != harness.Stopped {
		t.Fatalf("state %s, want %s", item.snap.State, harness.Stopped)
	}
}

// Another task's words replace the running request. The first card says it
// stopped, and none of its late events reach the second.
func TestSGLiveSecondTask(t *testing.T) {
	a, first := speakToSGLive(t, sgliveEndpoint(t, "stop_then_send"), "start the long job")
	a.pump("an action", func() bool { return len(first.snap.Steps) > 0 })
	a.tasksUI.draft, a.tasks.to = "write Ada in the name box", ""
	a.sendTask()
	a.pump("the second task", func() bool {
		return len(a.tasks.items) == 2 && !a.tasks.items[0].snap.State.Busy() && !first.snap.State.Busy()
	})
	second := a.tasks.items[0]
	if first.snap.State != harness.Stopped || second.snap.State != harness.Waiting || second.snap.Result != "The name is Ada." {
		t.Fatalf("first %s, second %s %q", first.snap.State, second.snap.State, second.snap.Result)
	}
	if card := sgliveCard(a, second); len(card.Details) != 2 || !strings.HasPrefix(card.Details[0], "click ") {
		t.Fatalf("details %q", card.Details)
	}
}

// sgliveRunning is a task that sent the requests, on a link without a gateway.
func sgliveRunning(requests ...string) *sgliveRun {
	l := &sgliveLink{turned: func(harness.Snapshot) {}}
	l.run = &sgliveRun{link: l, sent: map[string]*sgliveScreen{}, changes: make(chan struct{}, 1), snap: harness.Snapshot{State: harness.Working}}
	for _, id := range requests {
		l.run.turn.Sent(id)
	}
	return l.run
}

// The events of an earlier task can arrive after the next one was sent.
func TestSGLiveLateEvents(t *testing.T) {
	r := sgliveRunning("new")
	for _, e := range []sglive.Event{{Request: "old", Type: "action"}, {Request: "old", Type: "done", Answer: "old"}, {Request: "old", Type: "ended"}, {Type: "stopped"}} {
		r.link.take(nil, e)
	}
	if snap := r.Snapshot(); snap.State != harness.Working || len(snap.Steps) != 0 {
		t.Fatalf("state %s, steps %v", snap.State, snap.Steps)
	}
	r.link.take(nil, sglive.Event{Request: "new", Type: "done", Answer: "new"})
	r.link.take(nil, sglive.Event{Request: "new", Type: "ended"})
	if snap := r.Snapshot(); snap.State != harness.Waiting || snap.Result != "new" {
		t.Fatalf("state %s, result %q", snap.State, snap.Result)
	}
}

// An event on its way when the user stops must not put the card back to work.
func TestSGLiveEventWhileStopping(t *testing.T) {
	r := sgliveRunning("a")
	r.snap.State = harness.Stopping
	for _, e := range []sglive.Event{{Request: "a", Type: "action"}, {Request: "a", Type: "confirm_request", ID: 1}} {
		r.link.take(nil, e)
		if snap := r.Snapshot(); snap.State != harness.Stopping || len(snap.Asks) != 0 {
			t.Fatalf("after %s: %s, asks %+v", e.Type, snap.State, snap.Asks)
		}
	}
}

// sgliveUntil waits until the run has the state.
func sgliveUntil(t *testing.T, r *sgliveRun, want harness.State) {
	t.Helper()
	late := time.After(4 * time.Second) // under sgliveStopWait
	for r.Snapshot().State != want {
		select {
		case <-r.changes:
		case <-late:
			t.Fatalf("state %s, want %s", r.Snapshot().State, want)
		}
	}
}

// Words that Stop overtakes never go out, so the gateway cannot end them.
func TestSGLiveStopBeforeTheWordsGoOut(t *testing.T) {
	r := sgliveRunning()
	r.link.endpoint = sglivetest.Serve(t, []string{`> {"type":"hello","pid":1}`, `> {"type":"text","text":"send the form","id":"a"}`,
		`< {"request": "a", "type":"confirm_request","id":1}`, `> {"type":"stop"}`, `< {"request": "a", "type":"ended"}`})
	r.snap.State = harness.Waiting
	if err := r.SayWithBackup("send the form", "", ""); err != nil {
		t.Fatal(err)
	}
	sgliveUntil(t, r, harness.Asking)
	r.link.wire.Lock()
	r.link.mu.Lock()
	r.turn.Ask = sglive.Ask{} // answered: words may follow
	r.showAsk()
	r.link.mu.Unlock()
	err := r.SayWithBackup("and print it", "", "")
	r.Stop()
	r.link.wire.Unlock()
	if err != nil {
		t.Fatal(err)
	}
	sgliveUntil(t, r, harness.Stopped)
}

// A new connection starts empty, so it must hear that the user still composes.
func TestSGLiveComposingAfterAReconnect(t *testing.T) {
	r := sgliveRunning()
	const hello, composing = `> {"type":"hello","pid":1}`, `> {"type":"composing","on":true}`
	r.link.endpoint = sglivetest.Serve(t, []string{hello, `> {"type":"text","text":"one","id":"a"}`, composing, sglivetest.Broken,
		hello, `> {"type":"text","text":"two","id":"b"}`, composing, `< {"request": "b", "type":"done"}`, `< {"request": "b", "type":"ended"}`})
	r.snap.State = harness.Waiting
	r.link.compose(true)
	for _, step := range []struct {
		words string
		end   harness.State
	}{{"one", harness.Failed}, {"two", harness.Waiting}} {
		if err := r.SayWithBackup(step.words, "", ""); err != nil {
			t.Fatal(err)
		}
		sgliveUntil(t, r, step.end)
	}
}

// The gateway counts questions and confirmations apart, so both can have id 1:
// an answer to the first must not reach the second.
func TestSGLiveAsksAreApart(t *testing.T) {
	r := sgliveRunning("a")
	r.link.take(nil, sglive.Event{Request: "a", Type: "assistant_message", Kind: "question", ID: 1, Text: "Which day?"})
	question := r.Snapshot().Asks[0]
	r.link.take(nil, sglive.Event{Type: "question_answered", ID: 1})
	if snap := r.Snapshot(); snap.State != harness.Working || len(snap.Asks) != 0 {
		t.Fatalf("after the answer: %s, %+v", snap.State, snap.Asks)
	}
	r.link.take(nil, sglive.Event{Request: "a", Type: "confirm_request", ID: 1})
	if ask := r.Snapshot().Asks[0]; ask.ID == question.ID || len(question.Questions) != 1 || len(ask.Questions) != 0 {
		t.Fatalf("question %+v, confirmation %+v", question, ask)
	}
}

// Without a text for the question, the gateway would drop the answer and wait on.
func TestSGLiveAnswerWithoutText(t *testing.T) {
	r := sgliveRunning("a")
	r.link.client = &sglive.Client{}
	r.link.take(r.link.client, sglive.Event{Request: "a", Type: "assistant_message", Kind: "question", ID: 1, Text: "Which day?"})
	ask := r.Snapshot().Asks[0].ID
	for _, answers := range []map[string]string{{}, {"another": "Friday"}, {ask: ""}} {
		if err := r.Answer(ask, answers); !errors.Is(err, harness.ErrNoAsk) {
			t.Errorf("%v: %v", answers, err)
		}
	}
}

func TestSGLiveQuestion(t *testing.T) {
	ask := func(t *testing.T, endpoint string) (*sessionApp, *taskItem, taskAskViewState) {
		a, item := speakToSGLive(t, endpoint, "book the workshop")
		a.pump("the question", func() bool { return item.snap.State == harness.Asking })
		card := sgliveCard(a, item)
		if len(card.Asks) != 1 || len(card.Asks[0].Questions) != 1 || card.Asks[0].Questions[0].Text != "Which day?" {
			t.Fatalf("asks %+v", card.Asks)
		}
		return a, item, card.Asks[0]
	}
	booked := func(t *testing.T, a *sessionApp, item *taskItem) {
		a.pump("the end", func() bool { return !item.snap.State.Busy() })
		if item.snap.State != harness.Waiting || item.snap.Result != "Booked for Friday." {
			t.Fatalf("state %s, result %q", item.snap.State, item.snap.Result)
		}
	}
	t.Run("answered on the card", func(t *testing.T) {
		a, item, ask := ask(t, sgliveEndpoint(t, "question"))
		a.chooseTaskOption(item.id, ask.ID, ask.Questions[0].ID, "Friday")
		booked(t, a, item)
	})
	t.Run("answered with a follow-up", func(t *testing.T) {
		a, item, _ := ask(t, sgliveEndpoint(t, "question_text"))
		a.tasksUI.draft, a.tasks.to = "Friday", item.id
		a.sendTask()
		booked(t, a, item)
	})
	t.Run("answered with another task", func(t *testing.T) {
		a, item, ask := ask(t, sgliveEndpoint(t, "question_replaced"))
		const words = "new task: open the form"
		a.chooseTaskOption(item.id, ask.ID, ask.Questions[0].ID, words)
		a.pump("the end", func() bool { return !item.snap.State.Busy() })
		if snap := item.snap; len(a.tasks.items) != 1 || snap.State != harness.Waiting || snap.Result != "The form is open." || !slices.Equal(snap.Words, []string{"book the workshop", words}) {
			t.Fatalf("%d cards, state %s, result %q, words %q", len(a.tasks.items), snap.State, snap.Result, snap.Words)
		}
	})
	t.Run("not answered", func(t *testing.T) {
		a, item, ask := ask(t, sglivetest.Serve(t, []string{`> {"type":"hello","pid":1}`, `> {"type":"text","text":"book the workshop","id":"a"}`,
			`< {"request": "a", "type":"assistant_message","kind":"question","text":"Which day?","id":4}`,
			`> {"type":"question_response","id":4,"text":"` + sgliveNoAnswer + `"}`,
			`< {"type":"question_answered","id":4}`, `< {"request": "a", "type":"done","answer":"Booked for Friday."}`, `< {"request": "a", "type":"ended"}`}))
		a.declineTask(item.id, ask.ID)
		booked(t, a, item)
	})
}

// A confirmation can open between Send and the message to the gateway, which
// then declines the action.
func TestSGLiveConfirmationOpensBeforeTheWordsGoOut(t *testing.T) {
	a, item := speakToSGLive(t, sglivetest.Serve(t, []string{`> {"type":"hello","pid":1}`, `> {"type":"text","text":"send the form","id":"a"}`,
		`< {"request": "a", "type":"task"}`, `< {"request": "a", "type":"action","action":{"action":"type","text":"Ada"}}`,
		`> {"type":"text","text":"yes, and print it","id":"b"}`, `< {"request": "a", "type":"declined"}`, `< {"request": "a", "type":"ended"}`,
		`< {"request": "b", "type":"task"}`, `< {"request": "b", "type":"done","answer":"Printed."}`, `< {"request": "b", "type":"ended"}`}), "send the form")
	a.pump("an action", func() bool { return len(item.snap.Steps) > 0 })
	run := item.run.(*sgliveRun)
	run.link.wire.Lock()
	err := run.SayWithBackup("yes, and print it", "", "")
	request, _, _ := strings.Cut(item.snap.Steps[0].ID, "/")
	run.link.mu.Lock()
	client := run.link.client
	run.link.mu.Unlock()
	run.link.take(client, sglive.Event{Request: request, Type: "confirm_request", ID: 1})
	run.link.wire.Unlock()
	if err != nil {
		t.Fatal(err)
	}
	a.pump("the end", func() bool { return item.snap.Result == "Printed." })
}

// The connection breaks while a confirmation is open. The gateway then drops the
// action and forgets the request, so the card must not offer the old question,
// and Try again must say what was asked, for a new approval.
func TestSGLiveBreaksWhileAsking(t *testing.T) {
	const (
		hello   = `> {"type":"hello","pid":1}`
		ask     = `< {"request": "a", "type":"confirm_request","action":{"action":"click","element":"Submit"},"id":1,"desktop":true}`
		typed   = `< {"request": "a", "type":"action","action":{"action":"type","text":"Ada"}}`
		look    = `< {"request": "a", "type":"task","text":"","route":"look"}`
		request = "write Ada and send the form"
		left    = "Look at the screen and do only what is left of this request: " + request
	)
	send := func(text string) string { return `> {"type":"text","id":"a","text":"` + text + `"}` }
	for name, tc := range map[string]struct {
		first, second []string // the actions that ran before each break
		again         string
	}{
		"done after the first break":  {nil, []string{typed}, request},
		"done before the first break": {[]string{typed}, nil, left},
		"done before both":            {[]string{typed}, []string{typed}, left},
	} {
		t.Run(name, func(t *testing.T) {
			lines := slices.Concat([]string{hello, send(request), look}, tc.first, []string{ask, sglivetest.Broken,
				hello, send(tc.again), look}, tc.second, []string{ask, sglivetest.Broken,
				hello, send(left), look, ask, `> {"type":"confirm","id":1,"ok":true}`, `< {"request": "a", "type":"done","answer":"Sent."}`, `< {"request": "a", "type":"ended"}`})
			a, item := speakToSGLive(t, sglivetest.Serve(t, lines), request)
			for range 2 {
				a.pump("the failure", func() bool { return item.snap.State == harness.Failed })
				if len(item.snap.Asks) != 0 || sgliveCard(a, item).Problem == nil {
					t.Fatalf("asks %+v after the connection broke", item.snap.Asks)
				}
				a.continueTask(item.id)
				a.pump("the retry", func() bool { return !a.tasks.sending && item.snap.State != harness.Failed })
			}
			a.pump("the confirmation", func() bool { return item.snap.State == harness.Asking })
			a.replyTask(item.id, item.snap.Asks[0].ID, true)
			a.pump("the end", func() bool { return !item.snap.State.Busy() })
			if item.snap.State != harness.Waiting || item.snap.Result != "Sent." {
				t.Fatalf("state %s, result %q", item.snap.State, item.snap.Result)
			}
		})
	}
}

// A follow-up that the gateway ignores or cannot route leaves the task running:
// its card keeps working, shows the question asked meanwhile, and can stop. On
// another card, the new request ends and the first task is stopped, as its card says.
func TestSGLiveRequestThatDoesNotStart(t *testing.T) {
	const (
		hello = `> {"type":"hello","pid":1}`
		first = `> {"type":"text","text":"send the form","id":"a"}`
		next  = `> {"type":"text","text":"nice weather","id":"b"}`
		look  = `< {"request": "a", "type":"task","text":"","route":"look"}`
		typed = `< {"request": "a", "type":"action","action":{"action":"type","text":"Ada"},"status":"succeeded"}`
		ask   = `< {"request": "a", "type":"confirm_request","action":{"action":"click","element":"Submit"},"id":1}`
		stop  = `> {"type":"stop"}`
		ended = `< {"request": "a", "type":"ended"}`
		over  = `< {"request": "b", "type":"ended"}`
	)
	for name, refused := range map[string]string{
		"ignored":    `< {"request": "b", "type":"ignored","text":"nice weather"}`,
		"not routed": `< {"request": "b", "type":"error","message":"busy","code":"model","terminal":false}`,
	} {
		t.Run(name+", same card", func(t *testing.T) {
			a, item := speakToSGLive(t, sglivetest.Serve(t, []string{hello, first, look, typed, next, ask, refused, over, stop, ended}), "send the form")
			a.pump("an action", func() bool { return len(item.snap.Steps) > 0 })
			a.tasksUI.draft, a.tasks.to = "nice weather", item.id
			a.sendTask()
			a.pump("the confirmation and the refusal", func() bool { return item.snap.State == harness.Asking && len(item.snap.Said) == 1 })
			if card := sgliveCard(a, item); len(card.Asks) != 1 || card.Asks[0].Command != "click Submit" {
				t.Fatalf("asks %+v", card.Asks)
			}
			a.stopTask(item.id)
			a.pump("the stop", func() bool { return item.snap.State == harness.Stopped })
		})
		t.Run(name+", another card", func(t *testing.T) {
			a, item := speakToSGLive(t, sglivetest.Serve(t, []string{hello, first, look, typed, stop, next, ended, refused, over}), "send the form")
			a.pump("an action", func() bool { return len(item.snap.Steps) > 0 })
			a.tasksUI.draft, a.tasks.to = "nice weather", ""
			a.sendTask()
			a.pump("the refusal", func() bool {
				return len(a.tasks.items) == 2 && !a.tasks.items[0].snap.State.Busy() && !item.snap.State.Busy()
			})
			want := harness.Waiting
			if name == "not routed" {
				want = harness.Failed
			}
			if second := a.tasks.items[0]; item.snap.State != harness.Stopped || second.snap.State != want {
				t.Fatalf("first %s, second %s", item.snap.State, second.snap.State)
			}
		})
	}
}

// A task can end while its follow-up is routed. If the follow-up is then refused,
// its card still shows how the task ended.
func TestSGLiveTaskEndsBeforeItsRefusedFollowUp(t *testing.T) {
	for name, tc := range map[string]struct {
		end     string
		want    harness.State
		result  string
		problem string
	}{
		"answer": {`< {"request": "a", "type":"done","answer":"Sent."}`, harness.Waiting, "Sent.", ""},
		"error":  {`< {"request": "a", "type":"error","message":"no quota","terminal":true}`, harness.Failed, "", "no quota"},
	} {
		t.Run(name, func(t *testing.T) {
			a, item := speakToSGLive(t, sglivetest.Serve(t, []string{`> {"type":"hello","pid":1}`, `> {"type":"text","text":"send the form","id":"a"}`,
				`< {"request": "a", "type":"task","text":"","route":"look"}`, `< {"request": "a", "type":"action","action":{"action":"type","text":"Ada"},"status":"succeeded"}`,
				`> {"type":"text","text":"nice weather","id":"b"}`, tc.end, `< {"request": "a", "type":"ended"}`,
				`< {"request": "b", "type":"ignored","text":"nice weather"}`, `< {"request": "b", "type":"ended"}`}), "send the form")
			a.pump("an action", func() bool { return len(item.snap.Steps) > 0 })
			a.tasksUI.draft, a.tasks.to = "nice weather", item.id
			a.sendTask()
			a.pump("the end", func() bool { return !a.tasks.sending && !item.snap.State.Busy() })
			snap := item.snap
			if snap.State != tc.want || snap.Result != tc.result || tc.problem != "" && (snap.Err == nil || snap.Err.Error() != tc.problem) {
				t.Fatalf("state %s, result %q, error %v", snap.State, snap.Result, snap.Err)
			}
			if len(snap.Said) != 1 {
				t.Fatalf("said %+v, want why the follow-up did not start", snap.Said)
			}
		})
	}
}

// A task goes on only with what began it, also after Voxt opens again.
func TestSGLiveTaskKeepsItsBackend(t *testing.T) {
	a := newSessionApp(t, "", func(*settings.Settings) {}, nil)
	for _, sglive := range []bool{true, false} {
		data, err := json.Marshal((&taskItem{id: "one", sglive: sglive}).saved(time.Now()))
		var saved savedTask
		if err != nil || json.Unmarshal(data, &saved) != nil {
			t.Fatal(err)
		}
		for _, now := range []bool{true, false} {
			a.tasks.sglive = now
			if problem := a.taskModelProblem(saved.item()); (problem != nil) != (sglive != now) {
				t.Errorf("began with SGLive %v, now %v: %+v", sglive, now, problem)
			}
		}
	}
}

func TestSGLiveProblems(t *testing.T) {
	t.Run("failed step", func(t *testing.T) {
		a, item := speakToSGLive(t, sgliveEndpoint(t, "failed"), "choose the missing option")
		a.pump("the end", func() bool { return item.snap.State == harness.Waiting })
		if card := sgliveCard(a, item); !slices.Equal(card.Details, []string{"Step failed: select Purple"}) {
			t.Fatalf("details %q", card.Details)
		}
	})
	t.Run("error", func(t *testing.T) {
		a, item := speakToSGLive(t, sgliveEndpoint(t, "error"), "ask the broken model")
		a.pump("the failure", func() bool { return item.snap.State == harness.Failed })
		if problem := sgliveCard(a, item).Problem; problem == nil || !strings.HasPrefix(problem.Text, "SGLive could not reach its model.") || !strings.Contains(problem.Detail, "500") {
			t.Fatalf("problem %+v", problem)
		}
	})
	t.Run("no change seen", func(t *testing.T) {
		a, item := speakToSGLive(t, sgliveEndpoint(t, "no_change"), "press the grey area")
		a.pump("the end", func() bool { return item.snap.State == harness.Waiting })
		if card := sgliveCard(a, item); !slices.Equal(card.Details, []string{"click the empty corner", "click the empty corner (no change seen)"}) {
			t.Fatalf("details %q", card.Details)
		}
	})
	t.Run("a result that nobody knows", func(t *testing.T) {
		action := func(id int, text, code, message string) string {
			return fmt.Sprintf(`< {"request": "a", "type": "action", "action_id": %d, "status": "uncertain", "code": %q, "message": %q, "action": {"action": "type", "text": %q}}`, id, code, message, text)
		}
		a, item := speakToSGLive(t, sglivetest.Serve(t, []string{`> {"type":"hello","pid":1}`, `> {"type":"text","text":"fill it in","id":"a"}`,
			action(1, "one", "", ""), action(2, "two", "unchanged", "no change seen"), action(3, "three", "unchecked", ""),
			action(4, "four", "unchanged", "no change seen"), action(5, "five", "", "no change seen"),
			`< {"request": "a", "type": "action_feedback", "action_id": 2, "status": "no_effect"}`,
			`< {"request": "a", "type": "action_feedback", "action_id": 5, "status": "no_effect"}`,
			`< {"request": "a", "type": "done", "answer": "Over."}`, `< {"request": "a", "type": "ended"}`}), "fill it in")
		a.pump("the end", func() bool { return item.snap.State == harness.Waiting })
		want := []string{"type one (not sure that it worked)", "type two (no change seen)", "type three", "type four", "type five (no change seen)"}
		if card := sgliveCard(a, item); !slices.Equal(card.Details, want) {
			t.Fatalf("details %q", card.Details)
		}
	})
	t.Run("failed single action", func(t *testing.T) {
		a, item := speakToSGLive(t, sglivetest.Serve(t, []string{`> {"type":"hello","pid":1}`, `> {"type":"text","text":"open Foo","id":"a"}`,
			`< {"request": "a", "type":"task","text":"open Foo","route":"open_app"}`,
			`< {"request": "a", "type":"action","action":{"action":"open_app","name":"Foo"},"status":"failed","message":"no such app"}`,
			`< {"request": "a", "type":"error","message":"Error: no such app","code":"screen","terminal":true}`, `< {"request": "a", "type":"ended"}`}), "open Foo")
		a.pump("the failure", func() bool { return !item.snap.State.Busy() })
		if card := sgliveCard(a, item); item.snap.State != harness.Failed || card.Problem == nil || card.Problem.Text != "SGLive could not read or use the screen." || !strings.Contains(card.Problem.Detail, "no such app") || !slices.Equal(card.Details, []string{"Step failed: open_app Foo"}) {
			t.Fatalf("state %s, problem %+v, details %q", item.snap.State, card.Problem, card.Details)
		}
	})
	t.Run("dictated text not typed", func(t *testing.T) {
		a, item := speakToSGLive(t, sgliveEndpoint(t, "dictation_failed"), "开始听写，今天天气不错")
		a.pump("the end", func() bool { return !item.snap.State.Busy() })
		if card := sgliveCard(a, item); item.snap.State != harness.Failed || len(card.Details) != 1 || !strings.HasPrefix(card.Details[0], "Step failed: type_text") {
			t.Fatalf("state %s, details %q", item.snap.State, card.Details)
		}
	})
	t.Run("no gateway", func(t *testing.T) {
		free, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		_ = free.Close() // nothing listens there now
		a, item := speakToSGLive(t, "ws://"+free.Addr().String()+"/ws", "send the form")
		a.pump("the failure", func() bool { return item.snap.State == harness.Failed })
		if problem := sgliveCard(a, item).Problem; problem == nil || !strings.HasPrefix(problem.Text, "Could not reach SGLive.") {
			t.Fatalf("problem %+v", problem)
		}
	})
}

// spoken replaces the voice: it keeps what was read aloud, and each reading
// lasts until it is silenced.
type spoken struct{ said, ended chan string }

func speakAnswers(a *app) spoken {
	s := spoken{make(chan string, 4), make(chan string, 4)}
	a.sayAnswer = func(ctx context.Context, text string) error {
		s.said <- text
		<-ctx.Done()
		s.ended <- text
		return ctx.Err()
	}
	return s
}

func hear(t *testing.T, what string, from chan string, want string) {
	t.Helper()
	select {
	case got := <-from:
		if got != want {
			t.Fatalf("%s: %q, want %q", what, got, want)
		}
	case <-time.After(5 * time.Second):
		t.Fatalf("%s: nothing, want %q", what, want)
	}
}

// The answer is read aloud, and the next recording silences it: the microphone
// would hear it.
func TestSGLiveSpeaksTheAnswer(t *testing.T) {
	a, item := speakToSGLive(t, sgliveEndpoint(t, "confirmed"), "send the form")
	voice := speakAnswers(a.app)
	a.pump("the confirmation", func() bool { return item.snap.State == harness.Asking })
	a.replyTask(item.id, item.snap.Asks[0].ID, true)
	a.pump("the end", func() bool { return !item.snap.State.Busy() })
	hear(t, "read aloud", voice.said, "Sent.")
	a.hotkeyFired(proto.HotkeyEventParams{Binding: hotkey.Task, Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap})
	a.pump("the next recording", func() bool { return a.sess.State == session.Recording })
	hear(t, "silenced", voice.ended, "Sent.")
}

func TestSGLiveSilence(t *testing.T) {
	answer := harness.Snapshot{State: harness.Waiting, Result: "Done."}
	for name, tc := range map[string]struct {
		end     harness.Snapshot
		prepare func(*sessionApp)
	}{
		"stopped":   {harness.Snapshot{State: harness.Stopped, Result: "Done."}, nil},
		"no answer": {harness.Snapshot{State: harness.Waiting}, nil},
		"recording": {answer, func(a *sessionApp) { a.sess.State = session.Recording }},
		"meeting": {answer, func(a *sessionApp) {
			a.meetMgr, a.meetSnap.State = &meeting.Manager{}, meeting.StateRecording
		}},
	} {
		t.Run(name, func(t *testing.T) {
			a := newSessionApp(t, "", func(*settings.Settings) {}, nil)
			a.useSGLive("ws://127.0.0.1:1/ws")
			voice := speakAnswers(a.app)
			sess, mgr, meet := a.sess, a.meetMgr, a.meetSnap
			if tc.prepare != nil {
				tc.prepare(a)
			}
			a.speakAnswer(tc.end)
			a.sess, a.meetMgr, a.meetSnap = sess, mgr, meet
			select {
			case got := <-voice.said:
				t.Fatalf("read aloud %q", got)
			case <-time.After(100 * time.Millisecond):
			}
		})
	}
	for name, silence := range map[string]func(*sessionApp, *taskItem){
		"new words": func(a *sessionApp, _ *taskItem) { a.speakAnswer(harness.Snapshot{State: harness.Working}) },
		"closed":    func(a *sessionApp, item *taskItem) { a.panelDrop(item.id) },
		"quit":      func(a *sessionApp, _ *taskItem) { a.quit() },
	} {
		t.Run(name, func(t *testing.T) {
			a := newSessionApp(t, "", func(*settings.Settings) {}, nil)
			a.useSGLive("ws://127.0.0.1:1/ws")
			voice := speakAnswers(a.app)
			item := &taskItem{id: "one", private: true}
			a.speakAnswer(answer)
			hear(t, "read aloud", voice.said, "Done.")
			silence(a, item)
			hear(t, "silenced", voice.ended, "Done.")
		})
	}
}

// Off by default, also with a gateway.
func TestSGLiveSpeaksOnlyWhenAsked(t *testing.T) {
	a := newSessionApp(t, "", func(*settings.Settings) {}, nil)
	a.useSGLive("ws://127.0.0.1:1/ws")
	if a.sayAnswer != nil {
		t.Fatal("a voice without " + sgliveSpeakEnv)
	}
	a.speakAnswer(harness.Snapshot{State: harness.Waiting, Result: "Done."})
	if a.hush != nil {
		t.Fatal("read aloud without a voice")
	}
}

func TestSayArguments(t *testing.T) {
	for text, want := range map[string][]string{
		"-v is text": {"-f", "-"},
		"已提交 Ada":    {"-f", "-", "-v", "Tingting"},
	} {
		if got := sayArgs(text); !slices.Equal(got, want) {
			t.Errorf("%q: %q, want %q", text, got, want)
		}
	}
}

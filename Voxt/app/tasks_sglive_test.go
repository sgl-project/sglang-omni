package main

import (
	"context"
	"encoding/json"
	"net"
	"os"
	"path/filepath"
	"slices"
	"strings"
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
func speakToSGLive(t *testing.T, endpoint, words string) (*sessionApp, *taskItem) {
	t.Helper()
	_, keys, _ := fileSetup(t, words, &fakeChat{text: words})
	a := newSessionApp(t, helpertest.Opt("selection", "please stop here")+","+script(t, hotkeyLine(0, hotkey.Task, proto.PhaseTrigger)), func(s *settings.Settings) {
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

// The gateway turns dictation off before it says stopped.
func TestSGLiveStopWhileItTypesDictation(t *testing.T) {
	lines := sglivetest.Lines(t, filepath.Join("internal", "sglive", "testdata", "dictation_stopped.txt"))
	stopped := slices.IndexFunc(lines, func(line string) bool { return strings.Contains(line, `"type": "stopped"`) })
	a, item := speakToSGLive(t, sglivetest.Serve(t, lines[:stopped+1]), "开始听写，今天天气不错")
	link := item.run.(*sgliveRun).link
	a.pump("the typing", func() bool {
		link.mu.Lock()
		defer link.mu.Unlock()
		return link.client != nil && link.client.State().Phase == sglive.Running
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
	a, first := speakToSGLive(t, sgliveEndpoint(t, "replaced"), "start the long job")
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

// The events of an earlier task can arrive after the next one was sent, before
// or after the gateway's client noticed the new request.
func TestSGLiveLateEvents(t *testing.T) {
	l := &sgliveLink{request: 2, turned: func(harness.Snapshot) {}}
	l.run = &sgliveRun{link: l, changes: make(chan struct{}, 1), snap: harness.Snapshot{State: harness.Working}}
	l.take(nil, sglive.Update{Event: sglive.Event{Type: "done", Answer: "old"}, State: sglive.State{Request: 1}, Ended: true})
	l.take(nil, sglive.Update{Event: sglive.Event{Type: "action"}, State: sglive.State{Request: 2, Phase: sglive.Routing}})
	if snap := l.run.Snapshot(); snap.State != harness.Working || len(snap.Steps) != 0 {
		t.Fatalf("state %s, steps %v", snap.State, snap.Steps)
	}
	l.take(nil, sglive.Update{Event: sglive.Event{Type: "done", Answer: "new"}, State: sglive.State{Request: 2}, Ended: true})
	if snap := l.run.Snapshot(); snap.State != harness.Waiting || snap.Result != "new" {
		t.Fatalf("state %s, result %q", snap.State, snap.Result)
	}
}

// The connection breaks while a confirmation is open. The gateway then drops the
// action and forgets the request, so the card must not offer the old question,
// and a completed screen action requires fresh instructions before retrying.
func TestSGLiveBreaksWhileAsking(t *testing.T) {
	const (
		hello   = `> {"type":"hello","pid":1}`
		ask     = `< {"type":"confirm_request","action":{"action":"click","element":"Submit"},"id":1,"desktop":true}`
		typed   = `< {"type":"action","action":{"action":"type","text":"Ada"}}`
		look    = `< {"type":"task","text":"","route":"look"}`
		request = "write Ada and send the form"
		left    = "I checked the name. Send the form now."
	)
	send := func(text string) string { return `> {"type":"text","text":"` + text + `"}` }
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
				hello, send(left), look, ask, `> {"type":"confirm","id":1,"ok":true}`, `< {"type":"done","answer":"Sent."}`})
			a, item := speakToSGLive(t, sglivetest.Serve(t, lines), request)
			for _, actions := range [][]string{tc.first, tc.second} {
				a.pump("the failure", func() bool { return item.snap.State == harness.Failed })
				if len(item.snap.Asks) != 0 || sgliveCard(a, item).Problem == nil {
					t.Fatalf("asks %+v after the connection broke", item.snap.Asks)
				}
				a.continueTask(item.id)
				if len(actions) != 0 {
					if a.tasks.sending || a.tasks.to != item.id || a.tasksUI.draft != "" || sgliveCard(a, item).CanContinue {
						t.Fatal("expected an empty review draft after the screen action")
					}
					a.tasksUI.draft = left
					a.sendTask()
				}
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
		first = `> {"type":"text","text":"send the form"}`
		next  = `> {"type":"text","text":"nice weather"}`
		look  = `< {"type":"task","text":"","route":"look"}`
		typed = `< {"type":"action","action":{"action":"type","text":"Ada"},"status":"succeeded"}`
		ask   = `< {"type":"confirm_request","action":{"action":"click","element":"Submit"},"id":1}`
		stop  = `> {"type":"stop"}`
		ended = `< {"type":"stopped","reason":"button"}`
	)
	for name, refused := range map[string]string{
		"ignored":    `< {"type":"ignored","text":"nice weather"}`,
		"not routed": `< {"type":"error","message":"busy","terminal":false}`,
	} {
		t.Run(name+", same card", func(t *testing.T) {
			a, item := speakToSGLive(t, sglivetest.Serve(t, []string{hello, first, look, typed, next, ask, refused, stop, ended}), "send the form")
			a.pump("an action", func() bool { return len(item.snap.Steps) > 0 })
			a.tasksUI.draft, a.tasks.to = "nice weather", item.id
			a.sendTask()
			a.pump("the question", func() bool { return item.snap.State == harness.Asking })
			if card := sgliveCard(a, item); len(card.Asks) != 1 || card.Asks[0].Command != "click Submit" || len(item.snap.Said) != 1 {
				t.Fatalf("asks %+v, said %+v", card.Asks, item.snap.Said)
			}
			a.stopTask(item.id)
			a.pump("the stop", func() bool { return item.snap.State == harness.Stopped })
		})
		t.Run(name+", another card", func(t *testing.T) {
			a, item := speakToSGLive(t, sglivetest.Serve(t, []string{hello, first, look, typed, next, refused, stop, ended,
				first, look, `< {"type":"done","answer":"Sent."}`}), "send the form")
			a.pump("an action", func() bool { return len(item.snap.Steps) > 0 })
			a.tasksUI.draft, a.tasks.to = "nice weather", ""
			a.sendTask()
			a.pump("the refusal", func() bool { return len(a.tasks.items) == 2 && !a.tasks.items[0].snap.State.Busy() })
			second := a.tasks.items[0]
			want := harness.Waiting
			if name == "not routed" {
				want = harness.Failed
			}
			// The recording takes the next words only after the stop.
			a.pump("the stop", func() bool {
				link := second.run.(*sgliveRun).link
				link.mu.Lock()
				defer link.mu.Unlock()
				return !item.snap.State.Busy() && !link.replaces && link.client.State().Phase == sglive.Idle
			})
			if item.snap.State != harness.Stopped || second.snap.State != want {
				t.Fatalf("first %s, second %s", item.snap.State, second.snap.State)
			}
			a.tasksUI.draft, a.tasks.to = "send the form", ""
			a.sendTask()
			a.pump("the third task", func() bool { return len(a.tasks.items) == 3 && a.tasks.items[0].snap.Result == "Sent." })
		})
	}
}

// A task can end while its follow-up is routed. If the follow-up is then refused,
// its card still shows how the task ended; another card does not.
func TestSGLiveTaskEndsBeforeItsRefusedFollowUp(t *testing.T) {
	for name, tc := range map[string]struct {
		end     string
		same    bool
		want    harness.State
		result  string
		problem string
	}{
		"answer":               {`< {"type":"done","answer":"Sent."}`, true, harness.Waiting, "Sent.", ""},
		"error":                {`< {"type":"error","message":"no quota","terminal":true}`, true, harness.Failed, "", "no quota"},
		"answer, another card": {`< {"type":"done","answer":"Sent."}`, false, harness.Waiting, "SGLive did not take this as a request.", ""},
	} {
		t.Run(name, func(t *testing.T) {
			a, item := speakToSGLive(t, sglivetest.Serve(t, []string{`> {"type":"hello","pid":1}`, `> {"type":"text","text":"send the form"}`,
				`< {"type":"task","text":"","route":"look"}`, `< {"type":"action","action":{"action":"type","text":"Ada"},"status":"succeeded"}`,
				`> {"type":"text","text":"nice weather"}`, tc.end, `< {"type":"ignored","text":"nice weather"}`}), "send the form")
			a.pump("an action", func() bool { return len(item.snap.Steps) > 0 })
			a.tasksUI.draft, a.tasks.to = "nice weather", ""
			if tc.same {
				a.tasks.to = item.id
			}
			a.sendTask()
			a.pump("the end", func() bool { return !a.tasks.sending && !a.tasks.items[0].snap.State.Busy() })
			snap := a.tasks.items[0].snap
			if snap.State != tc.want || snap.Result != tc.result || tc.problem != "" && (snap.Err == nil || snap.Err.Error() != tc.problem) {
				t.Fatalf("state %s, result %q, error %v", snap.State, snap.Result, snap.Err)
			}
			if tc.same && len(snap.Said) != 1 {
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
		if problem := sgliveCard(a, item).Problem; problem == nil || problem.Text != "SGLive could not do this request." || !strings.Contains(problem.Detail, "500") {
			t.Fatalf("problem %+v", problem)
		}
	})
	t.Run("failed single action", func(t *testing.T) {
		a, item := speakToSGLive(t, sglivetest.Serve(t, []string{`> {"type":"hello","pid":1}`, `> {"type":"text","text":"open Foo"}`,
			`< {"type":"task","text":"open Foo","route":"open_app"}`,
			`< {"type":"action","action":{"action":"open_app","name":"Foo"},"status":"failed","message":"no such app"}`,
			`< {"type":"error","message":"Error: no such app","terminal":true}`}), "open Foo")
		a.pump("the failure", func() bool { return !item.snap.State.Busy() })
		if card := sgliveCard(a, item); item.snap.State != harness.Failed || card.Problem == nil || !strings.Contains(card.Problem.Detail, "no such app") || !slices.Equal(card.Details, []string{"Step failed: open_app Foo"}) {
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

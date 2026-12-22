package main

import (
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
	a.replyTask(item.id, card.Asks[0].ID, true)
	a.pump("the end", func() bool { return !item.snap.State.Busy() })
	card = sgliveCard(a, item)
	if item.snap.State != harness.Waiting || item.snap.Result != "Sent." || !slices.Equal(card.Details, []string{"click Submit"}) || card.Status != "Model reply" && card.Status != "Result ready" {
		t.Fatalf("state %s, result %q, details %q, status %q", item.snap.State, item.snap.Result, card.Details, card.Status)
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
	l := &sgliveLink{request: 2}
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

package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive/sglivetest"
)

const sendThe = "send the form"

// lookAndCall are the lines of a gateway that looks at the fake helper's window
// (helpertest's screenControls) and then calls for a click on control.
// Note (Jiaxin Deng): written by hand, because no gateway plans clicks for a client yet.
func lookAndCall(t *testing.T, control int) []string {
	t.Helper()
	slack := helpertest.Apps["com.tinyspeck.slackmacgap"]
	output, err := json.Marshal(sglive.Look{View: "view-1", Window: fmt.Sprintf("window-%d", slack.PID), App: slack.Name, Title: "Form",
		Size: [2]float64{1440, 900}, ImageSize: [2]int{1280, 800}, Controls: []proto.ScreenControl{
			{Role: "field", Name: "Note", Rect: [4]float64{100, 100, 500, 130}},
			{Role: "checkbox", Name: "Remember", State: "unchecked", Rect: [4]float64{100, 150, 120, 170}},
			{Role: "button", Name: "Send", Rect: [4]float64{100, 200, 180, 230}},
		}})
	if err != nil {
		t.Fatal(err)
	}
	image, err := json.Marshal(helpertest.Shot(slack.PID))
	if err != nil {
		t.Fatal(err)
	}
	return []string{
		`< {"type": "ready", "screen": "client"}`,
		`> {"pid":1,"screen":true,"type":"hello"}`,
		`> {"app":"Slack","id":"r1","text":"` + sendThe + `","type":"text"}`,
		`< {"request": "r1", "type": "task", "route": "look"}`,
		`< {"request": "r1", "type": "call", "call_id": "c1", "name": "look", "arguments": {}}`,
		`> {"type":"call_result","call_id":"c1","output":` + string(output) + `,"image":` + string(image) + `}`,
		fmt.Sprintf(`< {"request": "r1", "type": "call", "call_id": "c2", "name": "act", "arguments": {"action": "click", "view": "view-1", "control": %d, "element": "it"}}`, control),
	}
}

func cameTo(output string) []string {
	return []string{`> {"type":"call_result","call_id":"c2","output":` + output + `}`,
		`< {"request": "r1", "type": "done", "status": "completed", "answer": "Over."}`, `< {"type": "ended", "request": "r1"}`}
}

// The gateway looks and clicks through Voxt. Only a risky control asks, by the
// name that it has on the screen, and Allow presses it once.
func TestSGLiveClicksHere(t *testing.T) {
	const declined = `{"result":"refused","reason":"declined","message":"The user did not allow it."}`
	for name, tc := range map[string]struct {
		control int
		ask     string // what the card asks for
		yes     bool
		output  string
	}{
		"a checkbox":        {2, "", false, `{"result":"done"}`},
		"Send, allowed":     {3, "click Send", true, `{"result":"done","confirmed":true}`},
		"Send, not allowed": {3, "click Send", false, declined},
	} {
		t.Run(name, func(t *testing.T) {
			a, item := speakToSGLive(t, sglivetest.Serve(t, slices.Concat(lookAndCall(t, tc.control), cameTo(tc.output))), sendThe)
			if tc.ask != "" {
				a.pump("the question", func() bool { return item.snap.State == harness.Asking })
				card := sgliveCard(a, item)
				if len(card.Asks) != 1 || card.Asks[0].Command != tc.ask {
					t.Fatalf("asks %+v", card.Asks)
				}
				if err := item.run.SayWithBackup("yes", "", ""); !errors.Is(err, errSGLiveConfirming) {
					t.Fatalf("words during the question: %v", err)
				}
				a.replyTask(item.id, card.Asks[0].ID, tc.yes)
			}
			a.pump("the end", func() bool { return !item.snap.State.Busy() })
			if item.snap.State != harness.Waiting || item.snap.Result != "Over." {
				t.Fatalf("state %s, result %q, %v", item.snap.State, item.snap.Result, item.snap.Err)
			}
			watch := &item.run.(*sgliveRun).link.watch
			a.pump("the end of the watch", func() bool {
				if !watch.mu.TryLock() {
					return false
				}
				defer watch.mu.Unlock()
				return !watch.on && !a.sgliveTrees
			})
		})
	}
}

// A task that an answer began looks and clicks like any other.
func TestSGLiveAnswerThatBeginsATaskClicksHere(t *testing.T) {
	const words = "new task: tick the box"
	lines := lookAndCall(t, 2)
	begun := strings.Split(strings.ReplaceAll(strings.Join(slices.Concat(lines[3:], cameTo(`{"result":"done"}`)), "\n"), `"r1"`, `"r2"`), "\n")
	a, item := speakToSGLive(t, sglivetest.Serve(t, slices.Concat(lines[:4], []string{
		`< {"request": "r1", "type": "assistant_message", "kind": "question", "text": "Which day?", "id": 4}`,
		`> {"type":"question_response","id":4,"request":"r2","text":"` + words + `"}`,
		`< {"request": "r2", "type": "user_text", "text": "` + words + `"}`, `< {"type": "ended", "request": "r1"}`,
	}, begun)), sendThe)
	a.pump("the question", func() bool { return item.snap.State == harness.Asking })
	ask := sgliveCard(a, item).Asks[0]
	a.chooseTaskOption(item.id, ask.ID, ask.Questions[0].ID, words)
	a.pump("the end", func() bool { return !item.snap.State.Busy() })
	if item.snap.State != harness.Waiting || item.snap.Result != "Over." {
		t.Fatalf("state %s, result %q, %v", item.snap.State, item.snap.Result, item.snap.Err)
	}
}

// A helper that restarts has no watch and no look, so the click that waited is not
// done, and the next step starts a new watch.
func TestSGLiveWatchesAgain(t *testing.T) {
	a, item := speakToSGLive(t, sglivetest.Serve(t, slices.Concat(lookAndCall(t, 3), cameTo(`{"result":"view_changed","message":"Another window is in front, or the window moved","confirmed":true}`))), sendThe)
	a.pump("the question", func() bool { return item.snap.State == harness.Asking })
	link := item.run.(*sgliveRun).link
	a.host.sup.Restart()
	a.pump("the loss of the watch", func() bool { return link.watch.spent.Load() })
	a.pump("the new helper", func() bool { return a.hstatus.State == helper.Ready })
	screen := &sgliveScreen{a: a.app, run: item.run.(*sgliveRun)}
	watched := make(chan error, 1)
	go func() { watched <- screen.Watch(t.Context()) }()
	a.pump("the new watch", func() bool { return len(watched) == 1 })
	if err := <-watched; err != nil || link.watch.spent.Load() {
		t.Fatalf("the watch: %v", err)
	}
	a.replyTask(item.id, sgliveCard(a, item).Asks[0].ID, true)
	a.pump("the end", func() bool { return !item.snap.State.Busy() })
}

// A request that never reached the gateway holds no watch for the next one.
func TestSGLiveForgetsAFailedDial(t *testing.T) {
	a, item := speakToSGLive(t, "ws://127.0.0.1:1", sendThe)
	a.pump("the failure", func() bool { return item.snap.State == harness.Failed })
	link := item.run.(*sgliveRun).link
	a.pump("an idle hand", func() bool { return !link.hand.Working() })
}

// A dictation holds the clicks too, and typing in another page keeps Voxt in front.
func TestSGLiveUserIsBusy(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.sess = session.Snapshot{State: session.Recording}
	if !a.taskComposing() {
		t.Error("a dictation does not count as the user's words")
	}
	a.sess = session.Snapshot{}
	a.router.Push(tasksPath)
	if a.writesHere(true) {
		t.Error("the empty draft of the Tasks page keeps Voxt in front")
	}
	a.router.Push("/history")
	if !a.writesHere(true) || a.writesHere(false) {
		t.Error("typing in another page does not keep Voxt in front")
	}
}

// The user's own click or key stops the task, and nothing is pressed.
func TestSGLiveUserInputStops(t *testing.T) {
	lines := append(lookAndCall(t, 2), sglivetest.EitherOrder, `> {"type":"stop"}`,
		`> {"type":"call_result","call_id":"c2","output":{"result":"refused","reason":"user_input","message":"The user took over the mouse or the keyboard."}}`,
		`< {"type": "ended", "request": "r1"}`)
	a, item := speakToSGLive(t, sglivetest.Serve(t, lines), sendThe, helpertest.Opt("screen-act", proto.ScreenUserInput))
	a.pump("the end", func() bool { return !item.snap.State.Busy() })
	if item.snap.State != harness.Stopped {
		t.Fatalf("state %s, %v", item.snap.State, item.snap.Err)
	}
}

// Stop closes the question and reaches a press that runs.
func TestSGLiveStopsAClick(t *testing.T) {
	for name, control := range map[string]int{"during the question": 3, "during the press": 2} {
		t.Run(name, func(t *testing.T) {
			lines := append(lookAndCall(t, control), sglivetest.EitherOrder, `> {"type":"stop"}`,
				`> {"type":"call_result","call_id":"c2","output":{"result":"refused","reason":"stopped","message":"The task was stopped."}}`,
				`< {"type": "ended", "request": "r1"}`)
			a, item := speakToSGLive(t, sglivetest.Serve(t, lines), sendThe, helpertest.Opt("screen-act", "hang"))
			if control == 3 {
				a.pump("the question", func() bool { return item.snap.State == harness.Asking })
			} else {
				a.pump("the press", func() bool { return len(a.host.sup.Status().Running) > 0 })
			}
			a.stopTask(item.id)
			a.pump("the end", func() bool { return !item.snap.State.Busy() })
			if item.snap.State != harness.Stopped || len(item.snap.Asks) != 0 {
				t.Fatalf("state %s, asks %+v", item.snap.State, item.snap.Asks)
			}
		})
	}
}

// Without the permission, the gateway hears which one is missing.
func TestSGLiveLooksWithoutPermission(t *testing.T) {
	lines := append(lookAndCall(t, 2)[:5], `> {"type":"call_result","call_id":"c1","output":{"error":"Voxt has no Screen Recording permission."}}`,
		`< {"request": "r1", "type": "error", "code": "screen", "message": "Voxt has no Screen Recording permission."}`, `< {"type": "ended", "request": "r1"}`)
	a, item := speakToSGLive(t, sglivetest.Serve(t, lines), sendThe, "no-screen")
	a.pump("the end", func() bool { return !item.snap.State.Busy() })
	if item.snap.State != harness.Failed || item.snap.Reason != reasonSGLiveScreen {
		t.Fatalf("state %s, reason %s", item.snap.State, item.snap.Reason)
	}
}

// Only an answer of the helper says that nothing was pressed.
func TestSGLivePressed(t *testing.T) {
	for name, tc := range map[string]struct {
		got  proto.ScreenActResult
		err  error
		want string
	}{
		"done":             {proto.ScreenActResult{Result: proto.ScreenDone, Via: "ax"}, nil, sglive.Done},
		"it moved":         {proto.ScreenActResult{Result: proto.ScreenViewChanged, Message: "It moved."}, nil, sglive.ViewChanged},
		"the user's input": {proto.ScreenActResult{Result: proto.ScreenRefused, Reason: proto.ScreenUserInput}, nil, sglive.Refused},
		"it took too long": {proto.ScreenActResult{Result: proto.ScreenRefused, Reason: proto.ScreenCancelled}, nil, sglive.Failed},
		"cancelled late":   {proto.ScreenActResult{Result: proto.ScreenUnsure}, nil, sglive.Unsure},
		"no watch":         {proto.ScreenActResult{}, &proto.Error{Code: proto.CodeBadRequest, Message: "screen.act needs screen.watch on"}, sglive.Failed},
		"the helper died":  {proto.ScreenActResult{}, errors.New("gone"), sglive.Unsure},
	} {
		if got := pressed(tc.got, tc.err); got.Result != tc.want || strings.Contains(got.Message, "gone") {
			t.Errorf("%s: %+v, want %s", name, got, tc.want)
		}
	}
}

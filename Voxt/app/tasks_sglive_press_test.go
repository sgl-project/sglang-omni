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
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive/sglivetest"
)

const sendThe = "send the form"

// lookAndCall are the lines of a gateway that looks at the fake helper's window
// (helpertest's screenControls) and then calls for a click on control.
func lookAndCall(t *testing.T, control int) []string {
	t.Helper()
	return lookAndAct(t, fmt.Sprintf(`{"action": "click", "view": "view-1", "control": %d, "element": "it"}`, control))
}

func lookAndAct(t *testing.T, arguments string) []string {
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
		`< {"request": "r1", "type": "call", "call_id": "c2", "name": "act", "arguments": ` + arguments + `}`,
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
		change  string // what the helper sees after the press
		output  string
		page    string // of the button Start that the click presses too
		icon    string // the button has no name
	}{
		"a checkbox":        {control: 2, change: proto.ScreenSeen, output: `{"result":"done","change":"seen","checked":"control"}`},
		"a dead checkbox":   {control: 2, change: proto.ScreenNone, output: `{"result":"done","change":"none"}`},
		"nobody checked":    {control: 2, output: `{"result":"done"}`},
		"Send, allowed":     {control: 3, ask: "click Send in Slack", yes: true, change: proto.ScreenSeen, output: `{"result":"done","change":"seen","checked":"control","confirmed":true}`},
		"Send, not allowed": {control: 3, ask: "click Send in Slack", output: declined},
		"a checkout page": {control: 2, ask: "click Start in Slack (on a checkout page)", yes: true, output: `{"result":"done"}`,
			page: "https://checkout.shop.test/start"}, // neither the card nor the gateway gets the address
		"a button without a name": {control: 2, ask: "click it in Slack (SGLive's words for a button without a name, on a checkout page)", yes: true, output: `{"result":"done"}`,
			page: "https://checkout.shop.test/start", icon: "1"},
		"another page": {control: 2, output: `{"result":"done"}`, page: "https://www.shop.test/tickets"},
	} {
		t.Run(name, func(t *testing.T) {
			came := cameTo(tc.output)
			details := []string(nil)
			if tc.change == proto.ScreenNone { // the gateway's next look shows none either
				came = slices.Insert(came, 1,
					`< {"request": "r1", "type": "action", "action_id": 1, "status": "uncertain", "code": "unchanged", "message": "no change seen", "action": {"action": "click", "element": "Remember"}}`,
					`< {"request": "r1", "type": "action_feedback", "action_id": 1, "status": "no_effect", "message": "The screen did not visibly change."}`)
				details = []string{"click Remember (no change seen)"}
			}
			a, item := speakToSGLive(t, sglivetest.Serve(t, slices.Concat(lookAndCall(t, tc.control), came)), sendThe, helpertest.Opt("screen-act", tc.change), helpertest.Opt("screen-page", tc.page), helpertest.Opt("screen-icon", tc.icon))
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
			if card := sgliveCard(a, item); !slices.Equal(card.Details, details) {
				t.Fatalf("details %q", card.Details)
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

// While the helper restarts, nobody sees the user's own input, so the task stops
// as if there was some. The next request gets a new watch.
func TestSGLiveWatchesAgain(t *testing.T) {
	again := []string{}
	for _, line := range lookAndCall(t, 2)[2:] {
		again = append(again, strings.NewReplacer(`"r1"`, `"r2"`, `"c1"`, `"c3"`, `"c2"`, `"c4"`).Replace(line))
	}
	lines := slices.Concat(lookAndCall(t, 3), []string{sglivetest.EitherOrder, `> {"type":"stop"}`,
		`> {"type":"call_result","call_id":"c2","output":{"result":"refused","reason":"user_input","message":"The user took over the mouse or the keyboard."}}`,
		`< {"type": "ended", "request": "r1"}`}, again, []string{`> {"type":"call_result","call_id":"c4","output":{"result":"done"}}`,
		`< {"request": "r2", "type": "done", "status": "completed", "answer": "Over."}`, `< {"type": "ended", "request": "r2"}`})
	a, item := speakToSGLive(t, sglivetest.Serve(t, lines), sendThe, "events-once") // else the new helper records again
	a.pump("the question", func() bool { return item.snap.State == harness.Asking })
	a.host.sup.Restart()
	a.pump("the stop", func() bool { return item.snap.State == harness.Stopped })
	a.pump("the new helper", func() bool { return a.hstatus.State == helper.Ready })
	a.tasksUI.draft, a.tasks.to = sendThe, item.id // written, so it can go on in any app
	a.sendTask()
	a.pump("the end", func() bool { return item.snap.Result == "Over." })
	if item.did.home.PID != 0 {
		t.Errorf("written words begin in %+v", item.did.home)
	}
}

// The helper can also say itself that its watch is gone.
func TestSGLiveStopsWithoutAWatch(t *testing.T) {
	r := sgliveRunning("a")
	r.link.watch.live.Store(true)
	for range 2 { // the second time there is no watch to lose
		r.link.unwatched()
		if state := r.Snapshot().State; state != harness.Stopped {
			t.Fatalf("state %s", state)
		}
		r.snap.State = harness.Stopped
	}
	r = sgliveRunning("a")
	if r.link.unwatched(); r.Snapshot().State != harness.Working {
		t.Error("a task that did not look at the screen yet")
	}
}

// The question names the app that the act is in, not the one the user spoke in.
func TestSGLiveAsksAboutTheAppOfTheLook(t *testing.T) {
	for app, want := range map[string]string{"Mail": "click Send in Mail", "": "click Send in Notes"} {
		r := sgliveRunning("a")
		screen := &sgliveScreen{run: r, request: "a", app: app, did: sgliveSaid(proto.App{PID: 5, Name: "Notes"}), target: proto.App{PID: 6, Name: "Slack"}}
		yes := make(chan bool)
		go func() { yes <- screen.Confirm(t.Context(), sglive.Question{Action: proto.ScreenClick, What: "Send"}) }()
		sgliveUntil(t, r, harness.Asking)
		ask := r.Snapshot().Asks[0]
		if ask.Step.Detail != want {
			t.Errorf("the card asks %q, want %q", ask.Step.Detail, want)
		}
		r.press.answer <- false
		<-yes
	}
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
	for _, tc := range []struct{ here, task, want bool }{
		{here: true, want: true}, {here: true, task: true, want: true},
		{task: true, want: true}, {want: false}, // a gateway with a screen of its own
	} {
		a.sgliveTypes = func() bool { return tc.here }
		a.sess = session.Snapshot{State: session.Recording, Task: tc.task}
		if a.taskComposing() != tc.want {
			t.Errorf("%+v: %v", tc, !tc.want)
		}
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

// The card names the app. A long label keeps the word that makes it risky, and a
// long name of an app does not hide it.
func TestSGLiveAskNamesTheApp(t *testing.T) {
	long := strings.Repeat("a", 39) + " Notes"
	for _, tc := range []struct {
		about     sglive.Question
		app, want string
	}{
		{sglive.Question{Action: proto.ScreenClick, What: "Send"}, "Mail", "click Send in Mail"},
		{sglive.Question{Action: proto.ScreenKey, What: "Enter (Send)"}, "Mail", "press Enter (Send) in Mail"},
		{sglive.Question{Action: proto.ScreenKey, What: "Command+w"}, "", "press Command+w"},
		{sglive.Question{Action: proto.ScreenClick, What: "Delete"}, "", "click Delete"},
		{sglive.Question{Action: proto.ScreenClick, What: strings.Repeat("b", 100) + "… Delete"}, long, "click " + strings.Repeat("b", 100) + "… Delete in " + long[:40] + "…"},
		{sglive.Question{Action: proto.ScreenClick, Checkout: true, Unnamed: true}, "Safari", "click a button without a name in Safari (on a checkout page)"},
	} {
		if got := sgliveAsk(tc.about, tc.app); got != tc.want {
			t.Errorf("%q, want %q", got, tc.want)
		}
	}
	i18n.SetLocale("zh-Hans")
	t.Cleanup(func() { i18n.SetLocale("en") })
	if got := sgliveAsk(sglive.Question{Action: proto.ScreenClick, What: "Send"}, "Mail"); got != "在“Mail”中点击“Send”" {
		t.Errorf("in Chinese: %q", got)
	}
}

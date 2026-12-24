package main

import (
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive/sglivetest"
)

// Resume repeats the request that broke off, with the answer that it asked for
// and without the words that never belonged to it.
func TestSGLiveResumesTheRequestThatRan(t *testing.T) {
	const left = "Look at the screen and do only what is left of this request: "
	for name, tc := range map[string]struct {
		events []string // after the follow-up "Friday"
		acted  bool
		again  string
	}{
		"an answer": {[]string{`< {"request": "r2", "type": "question_answered", "id": 2, "text": "Friday"}`, `< {"type": "ended", "request": "r2"}`}, false, sendThe + `\nFriday`},
		"an answer after an act": {[]string{`< {"request": "r2", "type": "question_answered", "id": 2, "text": "Friday"}`, `< {"type": "ended", "request": "r2"}`},
			true, left + sendThe + `\nFriday`},
		"an ignored follow-up": {[]string{`< {"request": "r2", "type": "ignored", "text": "Friday"}`, `< {"type": "ended", "request": "r2"}`}, false, sendThe},
		"a new request":        {[]string{`< {"type": "ended", "request": "r1"}`, `< {"request": "r2", "type": "task", "route": "look"}`}, false, "Friday"},
	} {
		t.Run(name, func(t *testing.T) {
			text := func(id, app, words string) string {
				return fmt.Sprintf(`> {"app":%q,"id":%q,"text":"%s","type":"text"}`, app, id, words)
			}
			hello := []string{`< {"type": "ready", "screen": "client"}`, `> {"pid":1,"screen":true,"type":"hello"}`}
			lines := slices.Concat(hello, []string{text("r1", "Slack", sendThe), `< {"request": "r1", "type": "task", "route": "look"}`,
				`< {"request": "r1", "type": "assistant_message", "kind": "question", "text": "Which day?", "id": 2}`,
				text("r2", "Slack", "Friday")}, tc.events, []string{sglivetest.Broken},
				hello, []string{text("r3", "Slack", tc.again), sglivetest.Broken}, // it breaks once more
				hello, []string{text("r4", "Slack", tc.again), `< {"request": "r4", "type": "done", "status": "completed", "answer": "Over."}`, `< {"type": "ended", "request": "r4"}`})
			a, item := speakToSGLive(t, sglivetest.Serve(t, lines), sendThe)
			a.pump("the question", func() bool { return item.snap.State == harness.Asking })
			first := item.did
			a.tasksUI.draft, a.tasks.to = "Friday", item.id
			a.sendTask()
			for range 2 {
				a.pump("the failure", func() bool { return !a.tasks.sending && item.snap.State == harness.Failed })
				if tc.acted {
					first.acts.Store(1)
				}
				a.continueTask(item.id)
				a.pump("the next try", func() bool { return !a.tasks.sending && item.snap.State != harness.Failed })
			}
			a.pump("the end", func() bool { return item.snap.Result == "Over." })
		})
	}
}

// A task that an answer began resumes with its own words, and an ordinary answer
// is not one.
func TestSGLiveResumesWhatAnAnswerBegan(t *testing.T) {
	const words = "new task: open the calendar"
	for name, tc := range map[string]struct {
		answer string
		events []string
		acted  bool
		again  string
	}{
		"a new task":         {words, []string{`< {"request": "r2", "type": "user_text", "text": "` + words + `"}`, `< {"type": "ended", "request": "r1"}`}, false, words},
		"after an act":       {words, []string{`< {"request": "r2", "type": "user_text", "text": "` + words + `"}`, `< {"type": "ended", "request": "r1"}`}, true, "Look at the screen and do only what is left of this request: " + words},
		"over at once":       {words, []string{`< {"type": "ended", "request": "r2"}`}, false, words},
		"not a new task":     {"Friday", []string{`< {"type": "question_answered", "id": 2}`}, false, sendThe},
		"nobody heard of it": {words, nil, false, sendThe},
	} {
		t.Run(name, func(t *testing.T) {
			hello := []string{`< {"type": "ready", "screen": "client"}`, `> {"pid":1,"screen":true,"type":"hello"}`}
			text := func(id, words string) string {
				return fmt.Sprintf(`> {"app":"Slack","id":%q,"text":"%s","type":"text"}`, id, words)
			}
			lines := slices.Concat(hello, []string{text("r1", sendThe), `< {"request": "r1", "type": "task", "route": "look"}`,
				`< {"request": "r1", "type": "assistant_message", "kind": "question", "text": "Which day?", "id": 2}`,
				fmt.Sprintf(`> {"type":"question_response","id":2,"request":"r2","text":%q}`, tc.answer)}, tc.events, []string{sglivetest.Broken},
				hello, []string{text("r3", tc.again), `< {"request": "r3", "type": "done", "status": "completed", "answer": "Over."}`, `< {"type": "ended", "request": "r3"}`})
			a, item := speakToSGLive(t, sglivetest.Serve(t, lines), sendThe)
			a.pump("the question", func() bool { return item.snap.State == harness.Asking })
			ask := sgliveCard(a, item).Asks[0]
			a.chooseTaskOption(item.id, ask.ID, ask.Questions[0].ID, tc.answer)
			a.pump("the failure", func() bool { return item.snap.State == harness.Failed })
			if tc.acted {
				item.asked().did.acts.Store(1)
			}
			a.continueTask(item.id)
			a.pump("the end", func() bool { return item.snap.Result == "Over." })
		})
	}
}

// Words of a draft that no longer holds the task cancel its act all the same.
func TestSGLiveWordsStopAnAct(t *testing.T) {
	lines := append(lookAndCall(t, 2), sglivetest.EitherOrder, `> {"app":"Slack","id":"r2","text":"and print it","type":"text"}`,
		`> {"type":"call_result","call_id":"c2","output":{"result":"refused","reason":"user_spoke","message":"The user speaks or writes."}}`,
		`< {"request": "r2", "type": "task", "route": "look"}`, `< {"type": "ended", "request": "r1"}`,
		`< {"request": "r2", "type": "done", "status": "completed", "answer": "Over."}`, `< {"type": "ended", "request": "r2"}`)
	a, item := speakToSGLive(t, sglivetest.Serve(t, lines), sendThe, helpertest.Opt("screen-act", "hang"))
	a.tasksUI.draft, a.tasks.to = "and print it", item.id
	a.syncTaskComposing()
	a.leaveTaskDraft()
	a.pump("the press", func() bool { return len(a.host.sup.Status().Running) > 0 })
	a.sendTask()
	a.pump("the end", func() bool { return !item.snap.State.Busy() })
	if item.snap.Result != "Over." {
		t.Fatalf("state %s, %v", item.snap.State, item.snap.Err)
	}
}

// Words on their way count as composing, or the gateway would call for the
// refused act again before it has them.
func TestSGLiveWordsOnTheirWayHoldTheTask(t *testing.T) {
	r := sgliveRunning("a")
	l := r.link
	joined := make(chan struct{}, 1)
	l.joined = func() { joined <- struct{}{} }
	l.endpoint = sglivetest.Serve(t, []string{`> {"type":"hello","pid":1}`, `> {"type":"composing","on":true}`, `> {"type":"composing","on":false}`,
		`< {"request": "a", "type": "ended"}`})
	l.wire.Lock()
	defer l.wire.Unlock()
	if _, err := l.connect(); err != nil {
		t.Fatal(err)
	}
	<-joined // the app asks again who is composing
	l.queued = 1
	l.syncComposing()
	l.sent()
	sgliveUntil(t, r, harness.Stopped) // the gateway heard both
}

// A follow-up from the card's microphone begins in the app that the user is in by
// then. The result can still be inserted where the task was first spoken.
func TestSGLiveCardMicrophoneBeginsInTheAppInFront(t *testing.T) {
	textEdit := helpertest.Apps["com.apple.TextEdit"]
	first := append(lookAndCall(t, 2), cameTo(`{"result":"done"}`)...)
	lines := slices.Concat(first, []string{`> {"app":"` + textEdit.Name + `","id":"r2","text":"` + sendThe + `","type":"text"}`,
		`< {"request": "r2", "type": "task", "route": "look"}`, `< {"request": "r2", "type": "call", "call_id": "c3", "name": "look", "arguments": {}}`,
		`> {"type":"call_result","call_id":"c3","output":{"error":"Another app is in front than the one the user spoke in"}}`, // the pretend helper stays in Slack
		`< {"request": "r2", "type": "done", "status": "completed", "answer": "Again."}`, `< {"type": "ended", "request": "r2"}`})
	a, item := speakToSGLive(t, sglivetest.Serve(t, lines), sendThe)
	a.pump("the first request", func() bool { return item.snap.Result == "Over." })
	spoke := item.target
	a.front = textEdit
	a.panelShowTask(item.id)
	a.taskMicrophone()
	a.front = proto.App{}
	a.pump("the recording", func() bool { return a.sess.State == session.Recording })
	a.speak()
	a.hotkeyFired(proto.HotkeyEventParams{Binding: hotkey.FinishID, Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap})
	a.pump("the draft", func() bool { return strings.TrimSpace(a.tasksUI.draft) != "" && !a.sess.State.Live() })
	front, activate := frontmostPID, activateTarget
	t.Cleanup(func() { frontmostPID, activateTarget = front, activate })
	back := make(chan int, 9)
	frontmostPID, a.front = os.Getpid, *selfFront() // the click on Send left Voxt in front
	activateTarget = func(pid int) (bool, time.Duration) { back <- pid; return true, 0 }
	a.sendTask()
	a.pump("the second request", func() bool { return item.snap.Result == "Again." })
	if item.did.home != textEdit || item.target != spoke || spoke.PID == textEdit.PID {
		t.Errorf("it begins in %+v, and its text goes to %+v", item.did.home, item.target)
	}
	if len(back) != 1 || <-back != textEdit.PID { // and not the app of the text, where Voxt would not look
		t.Error("the look did not bring back TextEdit alone")
	}
}

// The app can be restarted before the user resumes. It is still where they spoke.
func TestSGLiveResumesInARestartedApp(t *testing.T) {
	again := append(lookAndCall(t, 2), cameTo(`{"result":"done"}`)...)
	a, item := speakToSGLive(t, sglivetest.Serve(t, slices.Concat(again[:3], []string{sglivetest.Broken}, again)), sendThe)
	a.pump("the failure", func() bool { return !a.tasks.sending && item.snap.State == harness.Failed })
	a.pump("the app in front", func() bool { return a.front == item.did.home })
	item.did.home.PID = 99999
	a.continueTask(item.id)
	a.pump("the end", func() bool { return !a.tasks.sending && !item.snap.State.Busy() })
	if item.snap.Result != "Over." {
		t.Errorf("state %s, %v", item.snap.State, item.snap.Err)
	}
}

// After a restart of Voxt nobody knows what was done, also before a gateway is
// connected and when the card shows no step.
func TestSGLiveResumesAfterARestart(t *testing.T) {
	left := append(lookAndCall(t, 2), cameTo(`{"result":"done"}`)...)
	left[2] = sendLeft
	a, item := speakToSGLive(t, sglivetest.Serve(t, slices.Concat(left[:2], []string{sendWhole, sglivetest.Broken}, left)), sendThe)
	a.pump("the failure", func() bool { return !a.tasks.sending && item.snap.State == harness.Failed })
	a.leaveTaskRun(item)
	item.did = nil
	a.sgliveTypes = func() bool { return false }
	a.continueTask(item.id)
	a.pump("the end", func() bool { return !a.tasks.sending && !item.snap.State.Busy() })
	if item.snap.Result != "Over." {
		t.Errorf("state %s, %v", item.snap.State, item.snap.Err)
	}
}

// The answer can come right before the connection breaks. The task is done, and
// the card offers nothing that would do it again.
func TestSGLiveIsDoneWithItsAnswer(t *testing.T) {
	lines := append(lookAndCall(t, 2), cameTo(`{"result":"done"}`)...)
	lines[len(lines)-1] = sglivetest.Broken // in place of ended
	a, item := speakToSGLive(t, sglivetest.Serve(t, lines), sendThe)
	a.pump("the end", func() bool { return !a.tasks.sending && !item.snap.State.Busy() })
	if card := sgliveCard(a, item); item.snap.State != harness.Waiting || item.snap.Result != "Over." || card.Problem != nil {
		t.Errorf("state %s, result %q, the card says %+v", item.snap.State, item.snap.Result, card.Problem)
	}
}

package main

import (
	"os"
	"slices"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive/sglivetest"
)

// A request begins in the app that the user spoke in. If they went to another
// one, it is not looked at, and one sentence ends the task.
func TestSGLiveLooksOnlyWhereTheUserSpoke(t *testing.T) {
	const why = "Another app is in front than the one the user spoke in"
	first := append(lookAndCall(t, 2), cameTo(`{"result":"done"}`)...)
	textEdit := helpertest.Apps["com.apple.TextEdit"]
	lines := slices.Concat(first, []string{
		`> {"app":"` + textEdit.Name + `","id":"r2","text":"write a note","type":"text"}`,
		`< {"request": "r2", "type": "task", "route": "look"}`,
		`< {"request": "r2", "type": "call", "call_id": "c3", "name": "look", "arguments": {}}`,
		`> {"type":"call_result","call_id":"c3","output":{"error":"` + why + `"}}`,
		`< {"request": "r2", "type": "error", "code": "screen", "message": "` + why + `"}`, `< {"type": "ended", "request": "r2"}`})
	a, item := speakToSGLive(t, sglivetest.Serve(t, lines), sendThe)
	a.pump("the first task", func() bool { return item.snap.Result == "Over." })
	if item.did.home != item.target || item.target.PID == 0 {
		t.Fatalf("the task begins in %+v, the user spoke in %+v", item.did.home, item.target)
	}
	a.taskSpoken("write a note", "", textEdit, "field", "") // Slack is in front
	a.sendTask()
	a.pump("the end", func() bool { return len(a.tasks.items) == 2 && !a.tasks.items[0].snap.State.Busy() })
	if snap := a.tasks.items[0].snap; snap.State != harness.Failed || snap.Err == nil || snap.Err.Error() != why || len(snap.Steps) != 0 {
		t.Fatalf("state %s, %v, steps %+v", snap.State, snap.Err, snap.Steps)
	}
	sayWhyItLeft(t, a, a.tasks.items[0])
}

// sayWhyItLeft checks that the card tells the user, in their language, that
// another app or a dialog is in front.
func sayWhyItLeft(t *testing.T, a *sessionApp, item *taskItem) {
	t.Helper()
	i18n.SetLocale("zh-Hans")
	defer i18n.SetLocale("en")
	if problem := sgliveCard(a, item).Problem; problem == nil || problem.Text != "现在最前面是别的 App 或系统弹窗，所以 SGLive 没有执行任何操作。请回到说话时所在的 App 再重试。" {
		t.Errorf("the card says %+v", problem)
	}
}

// A spoken key says the same, and any later error something else.
func TestSGLiveSaysThatTheUserLeft(t *testing.T) {
	const why = "Another app is in front than the one the user spoke in"
	a := newSessionApp(t, "", func(*settings.Settings) {}, nil)
	a.pump("the app in front", func() bool { return a.front.PID != 0 })
	for name, tc := range map[string]struct {
		target proto.App // where the user spoke
		again  int       // its new process
		code   string
		want   harness.Reason
	}{
		"another app":             {helpertest.Apps["com.apple.TextEdit"], 0, "screen", reasonSGLiveMoved},
		"the model did not run":   {helpertest.Apps["com.apple.TextEdit"], 0, "model", reasonSGLiveModel},
		"the same app":            {a.front, 0, "screen", reasonSGLiveScreen},
		"the same app, restarted": {proto.App{PID: 1, BundleID: a.front.BundleID}, a.front.PID, "screen", reasonSGLiveScreen},
	} {
		r := sgliveRunning("a")
		screen := &sgliveScreen{a: a.app, run: r, did: sgliveSaid(tc.target), again: tc.again}
		got := make(chan proto.ScreenTargetResult, 1)
		go func() {
			got <- screen.Target(t.Context(), proto.ScreenTargetParams{Action: proto.ScreenKey, Key: "Command+a"})
			a.post(func() {})
		}()
		a.pump("the target", func() bool { return len(got) == 1 })
		r.link.take(nil, sglive.Event{Request: "a", Type: "error", Code: tc.code, Message: why})
		r.link.take(nil, sglive.Event{Request: "a", Type: "ended"})
		if snap := r.Snapshot(); snap.Reason != tc.want {
			t.Errorf("%s: %s, want %s", name, snap.Reason, tc.want)
		}
	}
}

// Voxt keeps the keyboard while the user types in one of its text fields.
func TestSGLiveLeavesTheKeyboardInATextField(t *testing.T) {
	a, tt := pageTester(t, "/transcribe")
	readyModels(a)
	drain := queuePosts(a)
	old, got := activateTarget, 0
	t.Cleanup(func() { activateTarget = old })
	activateTarget = func(pid int) (bool, time.Duration) { got = pid; return true, 0 }
	a.front = *selfFront()
	screen := &sgliveScreen{a: a, did: sgliveSaid(proto.App{PID: 41})}
	front := func() int {
		got = 0
		over := make(chan struct{})
		go func() { screen.Front(t.Context()); close(over) }()
		for {
			select {
			case <-over:
				return got
			case <-time.After(time.Millisecond):
				drain()
			}
		}
	}
	click(t, tt, "Your rules")
	click(t, tt, "System prompt for Transcribe")
	if pid := front(); pid != 0 {
		t.Errorf("in a text field: brought back %d", pid)
	}
	click(t, tt, "What the language model receives")
	if pid := front(); pid != 41 {
		t.Errorf("on a button: brought back %d, want 41", pid)
	}
}

// Only the first look and the first act of a request are bound to that app: the
// task can open others.
func TestSGLiveHome(t *testing.T) {
	a := newSessionApp(t, "", func(*settings.Settings) {}, nil)
	const spoke, worked = 41, 42
	var got chan int
	old := activateTarget
	t.Cleanup(func() { activateTarget = old })
	activateTarget = func(pid int) (bool, time.Duration) { got <- pid; return true, 0 }
	said := proto.App{PID: spoke, Name: "Mail"}
	acted := sgliveSaid(said)
	acted.acts.Store(1)
	a.pump("the app in front", func() bool { return a.front.PID != 0 })
	a.front, a.lastOther = proto.App{PID: os.Getpid()}, proto.App{PID: worked}
	for name, tc := range map[string]struct {
		screen sgliveScreen
		looks  bool // although an app without that pid is in front
		back   int
	}{
		"the first look":         {sgliveScreen{did: sgliveSaid(said)}, false, spoke},
		"a later look":           {sgliveScreen{did: sgliveSaid(said), looked: true}, true, worked},
		"after an act":           {sgliveScreen{did: acted}, true, worked},
		"the app is not known":   {sgliveScreen{did: sgliveSaid(proto.App{})}, true, worked},
		"the user spoke to Voxt": {sgliveScreen{did: sgliveSaid(proto.App{PID: os.Getpid()})}, true, worked},
	} {
		t.Run(name, func(t *testing.T) {
			s := &tc.screen
			s.a, s.target = a.app, said
			got = make(chan int, 1)
			wake := func() { a.post(func() {}) } // pump asks after each post
			go func() { s.Front(t.Context()); wake() }()
			a.pump("the front", func() bool { return len(got) == 1 })
			if pid := <-got; pid != tc.back {
				t.Errorf("brought back %d, want %d", pid, tc.back)
			}
			a.tasksUI.draft, a.draftChanged = "and the", a.now() // the user writes in Voxt
			over := make(chan bool, 1)
			go func() { s.Front(t.Context()); over <- true; wake() }()
			a.pump("no app", func() bool { return len(over) == 1 })
			a.tasksUI.draft = ""
			if len(got) != 0 {
				t.Error("took the keyboard from the user's words in Voxt")
			}
			looked := make(chan error, 1)
			go func() { _, err := s.Look(t.Context()); looked <- err; wake() }()
			a.pump("the look", func() bool { return len(looked) == 1 })
			if err := <-looked; (err == nil) != tc.looks || s.looked != tc.looks {
				t.Errorf("the look: %v, looked %v", err, s.looked)
			}
		})
	}
}

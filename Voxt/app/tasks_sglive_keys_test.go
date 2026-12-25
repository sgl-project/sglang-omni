package main

import (
	"path/filepath"
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive/sglivetest"
)

// Text, keys and apps go through Voxt, which takes the keyboard off its panel
// before it types. A key asks by what it presses in the window (helpertest's Send).
func TestSGLiveTypesAndPressesKeysHere(t *testing.T) {
	for name, tc := range map[string]struct {
		act    string
		ask    string // what the card asks for
		yes    bool
		output string
		keyed  bool // the panel may keep the keyboard
	}{
		"text":               {act: `{"action": "type", "text": "hello", "view": "view-1"}`, output: `{"result":"done","change":"seen","checked":"value"}`},
		"a shortcut":         {act: `{"action": "key", "key": "Command+l", "view": "view-1"}`, output: `{"result":"done"}`},
		"a held key":         {act: `{"action": "key", "key": "ArrowRight+d", "ms": 800, "view": "view-1"}`, output: `{"result":"done"}`},
		"Return, allowed":    {act: `{"action": "key", "key": "Enter", "view": "view-1"}`, ask: "press Enter (Send) in Slack", yes: true, output: `{"result":"done","confirmed":true}`},
		"a marked key":       {act: `{"action": "key", "key": "a", "view": "view-1", "ask": true}`, ask: "press a in Slack", yes: true, output: `{"result":"done","confirmed":true}`},
		"a close, forbidden": {act: `{"action": "key", "key": "Command+w", "view": "view-1"}`, ask: "press Command+w in Slack", output: `{"result":"refused","reason":"declined","message":"The user did not allow it."}`},
		"an app":             {act: `{"action": "open_app", "name": "TextEdit"}`, output: `{"result":"done"}`, keyed: true},
		"no such app":        {act: `{"action": "open_app", "name": "Nothing"}`, output: `{"result":"failed","message":"There is no app of that name"}`, keyed: true},
		"an old look":        {act: `{"action": "key", "key": "a", "view": "view-0"}`, output: `{"result":"view_changed","message":"Another window is in front, or the window moved"}`},
	} {
		t.Run(name, func(t *testing.T) {
			a, item := speakToSGLive(t, sglivetest.Serve(t, slices.Concat(lookAndAct(t, tc.act), cameTo(tc.output))), sendThe)
			a.panel.keyed = true // the user pressed the card
			if tc.ask != "" {
				a.pump("the question", func() bool { return item.snap.State == harness.Asking })
				card := sgliveCard(a, item)
				if len(card.Asks) != 1 || card.Asks[0].Command != tc.ask {
					t.Fatalf("asks %+v", card.Asks)
				}
				a.replyTask(item.id, card.Asks[0].ID, tc.yes)
			}
			a.pump("the end", func() bool { return !item.snap.State.Busy() })
			if item.snap.State != harness.Waiting || item.snap.Result != "Over." {
				t.Fatalf("state %s, result %q, %v", item.snap.State, item.snap.Result, item.snap.Err)
			}
			if a.panel.keyed != tc.keyed {
				t.Errorf("the panel has the keyboard: %v", a.panel.keyed)
			}
			if got := pastes(t, a); len(got) != 0 {
				t.Errorf("a dictation's paste: %+v", got)
			}
		})
	}
}

// A spoken key goes to the app where the user spoke, without a look, and to no other.
func TestSGLivePressesASpokenKey(t *testing.T) {
	lines := sglivetest.Lines(t, filepath.Join("internal", "sglive", "testdata", "calls_key.txt"))
	a, item := speakToSGLive(t, sglivetest.Serve(t, lines), "全选")
	a.pump("the end", func() bool { return !item.snap.State.Busy() })
	if item.snap.State != harness.Waiting || item.snap.Err != nil {
		t.Fatalf("state %s, %v", item.snap.State, item.snap.Err)
	}
	screen := &sgliveScreen{a: a.app, target: proto.App{PID: 1}} // the user spoke in an app that is not in front
	got := make(chan proto.ScreenTargetResult, 1)
	go func() {
		got <- screen.Target(t.Context(), proto.ScreenTargetParams{Action: proto.ScreenKey, Key: "Command+a"})
	}()
	a.pump("the target", func() bool { return len(got) == 1 })
	if r := <-got; r.Result != proto.ScreenViewChanged || r.Target != "" {
		t.Errorf("another app in front: %+v", r)
	}
	// A task of an earlier run of Voxt does not know its app.
	screen = &sgliveScreen{a: a.app, did: sgliveUnknown()}
	if r := screen.Target(t.Context(), proto.ScreenTargetParams{Action: proto.ScreenKey, Key: "Command+a"}); r.Result != proto.ScreenFailed || r.Message != "Voxt does not know which app the key is for." {
		t.Errorf("no app: %+v", r)
	}
}

// Stop answers at once although a key is held or an app opens.
func TestSGLiveStopsAKey(t *testing.T) {
	for name, act := range map[string]string{
		"a held key": `{"action": "key", "key": "d", "ms": 3000, "view": "view-1"}`, "an app": `{"action": "open_app", "name": "TextEdit"}`,
	} {
		t.Run(name, func(t *testing.T) {
			lines := append(lookAndAct(t, act), sglivetest.EitherOrder, `> {"type":"stop"}`,
				`> {"type":"call_result","call_id":"c2","output":{"result":"refused","reason":"stopped","message":"The task was stopped."}}`,
				`< {"type": "ended", "request": "r1"}`)
			a, item := speakToSGLive(t, sglivetest.Serve(t, lines), sendThe, helpertest.Opt("screen-act", "hang"))
			a.pump("the act", func() bool { return len(a.host.sup.Status().Running) > 0 })
			a.stopTask(item.id)
			a.pump("the end", func() bool { return !item.snap.State.Busy() })
			if item.snap.State != harness.Stopped {
				t.Fatalf("state %s", item.snap.State)
			}
		})
	}
}

// Every kind of act tells the gateway whether the screen changed, but for typed
// text, which is read back, and an app, which came to the front.
func TestSGLiveTellsTheChangeOfEveryAct(t *testing.T) {
	const seen = `{"result":"done","change":"seen","checked":"control"}`
	for name, tc := range map[string]struct{ act, output string }{
		"a click": {`{"action": "click", "view": "view-1", "control": 2}`, seen},
		"a key":   {`{"action": "key", "view": "view-1", "key": "Command+l"}`, seen},
		"text":    {`{"action": "type", "view": "view-1", "text": "hello"}`, `{"result":"done","change":"seen","checked":"value"}`},
		"an app":  {`{"action": "open_app", "name": "TextEdit"}`, `{"result":"done"}`},
	} {
		t.Run(name, func(t *testing.T) {
			a, item := speakToSGLive(t, sglivetest.Serve(t, slices.Concat(lookAndAct(t, tc.act), cameTo(tc.output))), sendThe,
				helpertest.Opt("screen-act", proto.ScreenSeen))
			a.pump("the end", func() bool { return !item.snap.State.Busy() })
			if item.snap.State != harness.Waiting {
				t.Fatalf("state %s, %v", item.snap.State, item.snap.Err)
			}
		})
	}
}

// What the helper checked reaches the gateway.
func TestSGLivePressedTellsTheChange(t *testing.T) {
	got := pressed(proto.ScreenActResult{Result: proto.ScreenDone, Via: "key", Change: "seen", Checked: "value"}, nil)
	if got != (sglive.Result{Result: sglive.Done, Change: "seen", Checked: "value"}) {
		t.Errorf("%+v", got)
	}
}

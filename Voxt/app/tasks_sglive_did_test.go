package main

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive/sglivetest"
)

const (
	sendWhole = `> {"app":"Slack","id":"r1","text":"` + sendThe + `","type":"text"}`
	sendLeft  = `> {"app":"Slack","id":"r1","text":"Look at the screen and do only what is left of this request: ` + sendThe + `","type":"text"}`
)

// Resume sends the whole request again only if no act of it can have been done,
// also when nothing on the card says so, and wherever the cursor was.
func TestSGLiveResumesOnlyWhatIsLeft(t *testing.T) {
	const moved = `{"result":"view_changed","message":"Another window is in front, or the window moved"}`
	for name, tc := range map[string]struct {
		view   string // of the click
		output string
		again  string
	}{
		"a click was done": {"view-1", `{"result":"done"}`, sendLeft},
		"nothing was done": {"view-0", moved, sendWhole},
	} {
		t.Run(name, func(t *testing.T) {
			act := fmt.Sprintf(`{"action": "click", "view": %q, "control": 2, "element": "it"}`, tc.view)
			lines := append(lookAndAct(t, act), `> {"type":"call_result","call_id":"c2","output":`+tc.output+`}`, sglivetest.Broken)
			hello := lines[:2]
			// The second try does nothing, and the third still knows what the first did.
			lines = slices.Concat(lines, hello, []string{tc.again, sglivetest.Broken}, hello, []string{tc.again,
				`< {"request": "r1", "type": "done", "status": "completed", "answer": "Over."}`, `< {"type": "ended", "request": "r1"}`})
			a, item := speakToSGLive(t, sglivetest.Serve(t, lines), sendThe)
			for range 2 {
				a.pump("the failure", func() bool { return !a.tasks.sending && item.snap.State == harness.Failed })
				item.field = "" // the user was in no text field
				if card := sgliveCard(a, item); card.Problem.Action != taskFixContinue {
					t.Fatalf("the card offers %+v", card.Problem)
				}
				a.continueTask(item.id)
				a.pump("the next try", func() bool { return !a.tasks.sending && item.snap.State != harness.Failed })
			}
			a.pump("the end", func() bool { return !item.snap.State.Busy() })
			if item.snap.Result != "Over." || item.request() != sendThe || slices.ContainsFunc(item.snap.Words, func(w string) bool { return strings.Contains(w, "Look at") }) {
				t.Errorf("result %q, request %q, words %q", item.snap.Result, item.request(), item.snap.Words)
			}
		})
	}
}

// An act counts from before it begins, and no more once it is certain that
// nothing was done.
func TestSGLiveCountsWhatMayBeDone(t *testing.T) {
	for result, want := range map[string]bool{sglive.Done: true, sglive.Unsure: true, sglive.Failed: false, sglive.Refused: false, sglive.ViewChanged: false} {
		did := &sgliveDid{}
		maybeDone(&did.acts, func() sglive.Result {
			if !did.acted() {
				t.Errorf("%s: Resume would send the whole request while the act runs", result)
			}
			return sglive.Result{Result: result}
		})
		if did.acted() != want {
			t.Errorf("%s: acted %v", result, did.acted())
		}
	}
	if !sgliveUnknown().acted() || !(*sgliveDid)(nil).acted() {
		t.Error("an earlier run of Voxt may have acted")
	}
}

// What was typed never goes out again, also when the text field is known. A
// dictation without a field cannot work, but another request can.
func TestSGLiveNeverRepeatsADictation(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.sgliveTypes = func() bool { return true }
	for name, tc := range map[string]struct {
		field           string
		typed, dictates bool
		want            bool
	}{
		"typed":                      {"field", true, true, true},
		"not typed":                  {"field", false, true, false},
		"a dictation, no field":      {"", false, true, true},
		"another request, no field":  {"", false, false, false},
		"another request in a field": {"field", false, false, false},
	} {
		item := &taskItem{sglive: true, field: tc.field, did: &sgliveDid{}}
		item.did.dictates.Store(tc.dictates)
		if tc.typed {
			item.did.typed.Store(1)
		}
		if got := a.sgliveNoRepeat(item); got != tc.want {
			t.Errorf("%s: %v", name, got)
		}
	}
	if !a.sgliveNoRepeat(&taskItem{sglive: true}) || a.sgliveNoRepeat(&taskItem{}) {
		t.Error("a task of an earlier run of Voxt")
	}
	own := &sgliveScreen{a: a, item: &taskItem{}, did: &sgliveDid{}, own: true}
	if got := own.Type(context.Background(), "Look at the screen"); got.Result != sglive.Refused {
		t.Errorf("Voxt typed its own words: %+v", got)
	}
}

// In dictation mode a follow-up can be typed although the words before it were
// not, and the gateway has not said so yet when the task breaks off.
func TestSGLiveNeverRepeatsATypedFollowUp(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.sgliveTypes = func() bool { return true }
	r := sgliveRunning("a", "b")
	first, second := &sgliveDid{}, &sgliveDid{}
	r.sent["a"] = &sgliveScreen{did: first, field: "field", said: []string{"Start dictation. A"}}
	r.sent["b"] = &sgliveScreen{did: second, field: "field", said: []string{"B"}}
	r.link.take(nil, sglive.Event{Request: "a", Type: "dictation", On: true, Typing: true})
	item := &taskItem{sglive: true, run: r, did: second}
	if a.sgliveNoRepeat(item) {
		t.Error("nothing was typed, and the card does not offer Resume")
	}
	second.typed.Store(1)
	if !a.sgliveNoRepeat(item) {
		t.Error("the card offers to type the follow-up again")
	}
}

// Another card can have left the dictation mode on. It would type Voxt's words.
func TestSGLiveResumeEndsTheDictationMode(t *testing.T) {
	click := lookAndCall(t, 2)
	lines := slices.Concat(click[:2], []string{`< {"type": "dictation", "on": true}`}, click[2:],
		[]string{`> {"type":"call_result","call_id":"c2","output":{"result":"done"}}`,
			`< {"type": "ended", "request": "r1"}`,
			`> {"type":"stop"}`, strings.Replace(sendLeft, "r1", "r2", 1),
			`< {"request": "r2", "type": "done", "status": "completed", "answer": "Over."}`, `< {"type": "ended", "request": "r2"}`})
	a, item := speakToSGLive(t, sglivetest.Serve(t, lines), sendThe)
	a.pump("the stop", func() bool { return !a.tasks.sending && item.snap.State == harness.Stopped })
	a.continueTask(item.id)
	a.pump("the end", func() bool { return item.snap.Result == "Over." })
}

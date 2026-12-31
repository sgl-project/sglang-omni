package main

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive/sglivetest"
)

const dictateHere = "开始听写，今天天气不错"

// calls are the first lines of a recording: the gateway calls for the text of
// dictateHere.
func calls(t *testing.T) []string {
	t.Helper()
	lines := sglivetest.Lines(t, filepath.Join("internal", "sglive", "testdata", "calls_dictation.txt"))
	for i, line := range lines {
		if strings.Contains(line, `"type": "call"`) {
			return lines[: i+1 : i+1]
		}
	}
	t.Fatal("the recording has no call")
	return nil
}

// holding is a helper option: the user's field holds text after the paste.
func holding(t *testing.T, text string) string {
	t.Helper()
	return reading(t, helpertest.Field{Value: strings.Repeat("x", 40) + text, Element: 1})
}

// reading is a helper option: what a read of the user's field after the paste gives.
func reading(t *testing.T, field helpertest.Field) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "read.jsonl")
	line, err := json.Marshal(field)
	if err == nil {
		err = os.WriteFile(path, line, 0o600)
	}
	if err != nil {
		t.Fatal(err)
	}
	return helpertest.Opt("read", path)
}

func pastes(t *testing.T, a *sessionApp) []proto.PasteParams {
	t.Helper()
	data, err := os.ReadFile(a.pasteLog)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		t.Fatal(err)
	}
	var all []proto.PasteParams
	for line := range strings.Lines(string(data)) {
		var p proto.PasteParams
		if err := json.Unmarshal([]byte(line), &p); err != nil {
			t.Fatal(err)
		}
		all = append(all, p)
	}
	return all
}

// waitForSGLive waits without running what was posted to the main thread, which
// an action needs before it types.
func waitForSGLive(t *testing.T, l *sgliveLink, what string, done func() bool) {
	t.Helper()
	for late := time.After(4 * time.Second); ; {
		l.mu.Lock()
		ok := done()
		l.mu.Unlock()
		if ok {
			return
		}
		select {
		case <-time.After(5 * time.Millisecond):
		case <-late:
			t.Fatalf("no %s", what)
		}
	}
}

// TestSGLiveDictatesHere: the gateway has no screen, so Voxt types the text into
// the field where the user spoke, once, and says whether the field has it.
func TestSGLiveDictatesHere(t *testing.T) {
	const otherText = "The field holds other text than what was typed." // in calls_unsure.txt
	for name, tc := range map[string]struct {
		recording, helper, message string
		state                      harness.State
	}{
		"typed":      {"calls_dictation", holding(t, "今天天气不错"), otherText, harness.Waiting},
		"other text": {"calls_unsure", holding(t, "今天天气"), otherText, harness.Failed},
		"unreadable": {"calls_unsure", reading(t, helpertest.Field{Error: proto.ReadUnreadable}),
			"The field changed, but Voxt could not read the text back.", harness.Failed},
	} {
		t.Run(name, func(t *testing.T) {
			lines := sglivetest.Lines(t, filepath.Join("internal", "sglive", "testdata", tc.recording+".txt"))
			for i := range lines {
				lines[i] = strings.ReplaceAll(lines[i], otherText, tc.message)
			}
			a, item := speakToSGLive(t, sglivetest.Serve(t, lines), dictateHere, tc.helper)
			a.panel.keyed = true // the user pressed the card
			a.pump("the end", func() bool { return !item.snap.State.Busy() })
			got := pastes(t, a)
			if len(got) != 1 || got[0].Text != "今天天气不错" || !got[0].TargetOnly || got[0].TargetPID != item.target.PID || got[0].TaskField != "test-field" {
				t.Fatalf("pasted %+v", got)
			}
			if item.snap.State != tc.state || len(item.snap.Steps) != 1 || item.field != "" || a.panel.keyed {
				t.Errorf("state %s, steps %+v, field %q, keyboard on the panel %v", item.snap.State, item.snap.Steps, item.field, a.panel.keyed)
			}
		})
	}
}

// Words that begin before the text is typed hold it back. The gateway hears of
// them first, and asks once more when they are thrown away.
func TestSGLiveDictationWaitsForTheUser(t *testing.T) {
	lines := sglivetest.Lines(t, filepath.Join("internal", "sglive", "testdata", "calls_user_spoke.txt"))
	// An event that the card shows tells the test that the answer went out.
	i := slices.IndexFunc(lines, func(line string) bool { return strings.Contains(line, `"on":false`) })
	lines = slices.Insert(lines, i, `< {"type": "action", "request": "r1", "action_id": 99, "action": {"action": "scroll"}}`)
	a, item := speakToSGLive(t, sglivetest.Serve(t, lines), dictateHere, holding(t, "今天天气不错"))
	link := item.run.(*sgliveRun).link
	waitForSGLive(t, link, "text on its way", func() bool { return link.client != nil && link.queued == 0 })
	a.tasksUI.draft = "wait"
	a.syncTaskComposing()
	a.pump("the answer to the gateway", func() bool { return len(item.snap.Steps) == 1 })
	if got := pastes(t, a); len(got) != 0 || !a.taskPaused(item) {
		t.Fatalf("pasted %+v while the user writes", got)
	}
	a.tasksUI.draft = ""
	a.syncTaskComposing()
	a.pump("the end", func() bool { return !item.snap.State.Busy() })
	if got := pastes(t, a); len(got) != 1 || item.snap.State != harness.Waiting {
		t.Fatalf("pasted %+v, state %s", got, item.snap.State)
	}
}

// Without this order the gateway would call again at once, and be refused again.
func TestSGLiveTellsOfTheWordsBeforeItsAnswer(t *testing.T) {
	r := sgliveRunning("a")
	r.link.endpoint = sglivetest.Serve(t, []string{`> {"type":"hello","pid":1}`, `> {"type":"composing","on":true}`,
		`> {"type":"call_result","call_id":"c1","output":{"result":"refused"}}`, `< {"type": "ended", "request": "a"}`})
	client, err := r.link.connect()
	if err != nil {
		t.Fatal(err)
	}
	r.link.composing = true // and its message is not on its way yet
	r.link.answer(client, "c1", sglive.Result{Result: sglive.Refused})
	sgliveUntil(t, r, harness.Stopped)
	_ = client.Close()
}

// After Stop nothing is typed, also if the gateway asks for it later.
func TestSGLiveStopBeforeItTypes(t *testing.T) {
	lines := calls(t)
	call := lines[len(lines)-1]
	lines = append(lines[:len(lines)-1], `> {"type":"stop"}`, call,
		`> {"type":"call_result","call_id":"c1","output":{"result":"refused","reason":"stopped","message":"The task was stopped."}}`,
		`< {"type": "ended", "request": "r1"}`)
	a, item := speakToSGLive(t, sglivetest.Serve(t, lines), dictateHere)
	link := item.run.(*sgliveRun).link
	waitForSGLive(t, link, "text on its way", func() bool { return link.client != nil && link.queued == 0 })
	a.stopTask(item.id)
	a.pump("the end", func() bool { return !item.snap.State.Busy() })
	if got := pastes(t, a); len(got) != 0 || item.snap.State != harness.Stopped {
		t.Fatalf("pasted %+v, state %s", got, item.snap.State)
	}
}

// An answer that begins a new task lets its request act here, unless the user
// pressed Stop before the gateway began it.
func TestSGLiveAnswerThatBeginsATaskActsHere(t *testing.T) {
	const words = "new task: " + dictateHere
	began := `< {"request": "r2", "type": "user_text", "text": "` + words + `"}`
	call := strings.ReplaceAll(calls(t)[len(calls(t))-1], `"r1"`, `"r2"`)
	asked := []string{`> {"type":"hello","pid":1}`, `> {"type":"text","text":"book the workshop","id":"r1"}`,
		`< {"request": "r1", "type":"assistant_message","kind":"question","text":"Which day?","id":4}`,
		`> {"type":"question_response","id":4,"request":"r2","text":"` + words + `"}`}
	for name, tc := range map[string]struct {
		more   []string
		stop   bool
		state  harness.State
		pastes int
	}{
		"goes on": {[]string{began, `< {"type": "ended", "request": "r1"}`, call,
			`> {"type":"call_result","call_id":"c1","output":{"result":"done","change":"seen","checked":"value"}}`,
			`< {"request": "r2", "type":"done","answer":"Typed."}`, `< {"type": "ended", "request": "r2"}`}, false, harness.Waiting, 1},
		"stopped": {[]string{`< {"type":"question_answered","id":4}`, `> {"type":"stop"}`, began, call,
			`> {"type":"call_result","call_id":"c1","output":{"result":"refused","reason":"stopped","message":"The task was stopped."}}`,
			`< {"type": "ended", "request": "r1"}`, `< {"type": "ended", "request": "r2"}`}, true, harness.Stopped, 0},
	} {
		t.Run(name, func(t *testing.T) {
			a, item := speakToSGLive(t, sglivetest.Serve(t, slices.Concat(asked, tc.more)), "book the workshop", holding(t, "今天天气不错"))
			a.pump("the question", func() bool { return item.snap.State == harness.Asking })
			ask := sgliveCard(a, item).Asks[0]
			a.chooseTaskOption(item.id, ask.ID, ask.Questions[0].ID, words)
			if tc.stop {
				a.pump("the gateway has the answer", func() bool { return item.snap.State == harness.Working })
				a.stopTask(item.id)
			}
			a.pump("the end", func() bool { return !item.snap.State.Busy() })
			if got := pastes(t, a); len(got) != tc.pastes || item.snap.State != tc.state {
				t.Fatalf("pasted %+v, state %s, %v", got, item.snap.State, item.snap.Err)
			}
		})
	}
}

// A connection that breaks ends the action: nobody would hear what it came to.
func TestSGLiveBreaksBeforeItTypes(t *testing.T) {
	a, item := speakToSGLive(t, sglivetest.Serve(t, append(calls(t), sglivetest.Broken)), dictateHere)
	link := item.run.(*sgliveRun).link
	waitForSGLive(t, link, "end of the connection", func() bool { return link.client == nil && link.queued == 0 })
	a.pump("the end", func() bool { return !item.snap.State.Busy() })
	if got := pastes(t, a); len(got) != 0 || item.snap.Reason != reasonSGLiveAway {
		t.Fatalf("pasted %+v, reason %s", got, item.snap.Reason)
	}
}

// An action that waits for the main thread types nothing once another card takes
// over, its card closes, or the gateway ends its request.
func TestSGLiveEndsBeforeItTypes(t *testing.T) {
	const action = `< {"type": "action", "request": "r1", "action_id": 99, "action": {"action": "scroll"}}`
	for name, tc := range map[string]struct {
		more []string
		end  func(t *testing.T, run *sgliveRun)
	}{
		"another card": {nil, func(t *testing.T, run *sgliveRun) {
			other := &sgliveRun{link: run.link, changes: make(chan struct{}, 1)}
			if err := other.SayWithBackup("开始听写，明天下雨", "", "", ""); err != nil {
				t.Fatal(err)
			}
		}},
		"closed": {nil, func(_ *testing.T, run *sgliveRun) { run.Close() }},
		"ended": {[]string{`< {"type": "ended", "request": "r1"}`}, func(t *testing.T, run *sgliveRun) {
			waitForSGLive(t, run.link, "end", func() bool { return !run.snap.State.Busy() })
		}},
	} {
		t.Run(name, func(t *testing.T) {
			lines := append(append(calls(t), action), tc.more...)
			a, item := speakToSGLive(t, sglivetest.Serve(t, lines), dictateHere)
			run := item.run.(*sgliveRun)
			waitForSGLive(t, run.link, "call", func() bool { return len(run.snap.Steps) == 1 })
			tc.end(t, run)
			a.drain(300 * time.Millisecond)
			if got := pastes(t, a); len(got) != 0 {
				t.Fatalf("pasted %+v", got)
			}
		})
	}
}

// Try again says the user's own words, because dictation begins with its phrase.
// It is gone once the text can be in the field.
func TestSGLiveDictatesAgain(t *testing.T) {
	recording := func(name string) []string {
		return sglivetest.Lines(t, filepath.Join("internal", "sglive", "testdata", name+".txt"))
	}
	changed := append(recording("calls_view_changed"), sglivetest.Broken)
	lines := slices.Concat(changed, changed, recording("calls_unsure"))
	a, item := speakToSGLive(t, sglivetest.Serve(t, lines), dictateHere, holding(t, "今天天气"), helpertest.Opt("switch", "com.apple.TextEdit"))
	for try := range 3 {
		a.pump("the failure", func() bool { return !a.tasks.sending && item.snap.State == harness.Failed })
		if try == 2 {
			break
		}
		if card := sgliveCard(a, item); card.Problem.Action != taskFixContinue || len(pastes(t, a)) != 0 {
			t.Fatalf("try %d: %+v", try, card.Problem)
		}
		if try == 1 { // the user goes back to the field
			item.target.PID = helpertest.Apps["com.apple.TextEdit"].PID
		}
		a.continueTask(item.id)
		a.pump("the next try", func() bool { return !a.tasks.sending && item.snap.State != harness.Failed })
	}
	if card := sgliveCard(a, item); card.CanContinue || card.Problem.Action != "" || card.Problem.Button != "" || card.Problem.Detail == "" {
		t.Errorf("can continue %v, problem %+v", card.CanContinue, card.Problem)
	}
	if a.continueTask(item.id); a.tasks.sending {
		t.Error("the words went out again")
	}
	// A try that began while the paste was still checked.
	late := sgliveScreen{a: a.app, item: item, target: item.target, field: "test-field", did: &sgliveDid{}}
	results := make(chan sglive.Result, 1)
	go func() { results <- late.Type(context.Background(), "今天天气不错") }()
	a.pump("the answer", func() bool { return len(results) == 1 })
	if got := <-results; got.Result != sglive.Refused || len(pastes(t, a)) != 1 {
		t.Errorf("%+v, pasted %+v", got, pastes(t, a))
	}
}

// Only text that reads back the same counts as typed (TestSGLiveDictatesHere).
func TestSGLiveTyped(t *testing.T) {
	front := proto.App{PID: 7}
	for name, tc := range map[string]struct {
		inserted deliver.Result
		want     string
	}{
		"another field":          {deliver.Result{Reason: deliver.ReasonNotFront}, sglive.ViewChanged},
		"no field":               {deliver.Result{Reason: deliver.ReasonNoTarget}, sglive.Refused},
		"a button":               {deliver.Result{Reason: deliver.ReasonNotEditable}, sglive.Refused},
		"a password field":       {deliver.Result{Reason: deliver.ReasonSecure}, sglive.Refused},
		"no permission":          {deliver.Result{Reason: deliver.ReasonNoAccess}, sglive.Refused},
		"no helper":              {deliver.Result{Reason: deliver.ReasonFailed, Err: errors.New("gone")}, sglive.Failed},
		"stopped":                {deliver.Result{Reason: deliver.ReasonFailed, Err: context.Canceled, To: front}, sglive.Failed},
		"the helper died":        {deliver.Result{Reason: deliver.ReasonFailed, Err: errors.New("gone"), To: front}, sglive.Unsure},
		"no change":              {deliver.Result{Reason: deliver.ReasonUnconfirmed, To: front}, sglive.Unsure},
		"another app holds keys": {deliver.Result{Reason: deliver.ReasonSecureInput, To: front}, sglive.Unsure},
		"a web page":             {deliver.Result{Inserted: true, To: front, Paste: proto.PasteResult{Check: proto.CheckUnchanged}}, sglive.Unsure},
		"a field without a text": {deliver.Result{Inserted: true, To: front, Paste: proto.PasteResult{Check: proto.CheckInserted}}, sglive.Unsure},
	} {
		got := typed(t.Context(), familyText{}, "今天天气不错", tc.inserted)
		if got.Result != tc.want || got.Checked != "" {
			t.Errorf("%s: %+v, want %s", name, got, tc.want)
		}
	}
}

package main

// Whole sessions on Linux: the app over a real supervisor and the fake
// helper process (helpertest: a tone as the microphone, scripted
// shortcuts, text I/O that logs what it pastes), and in-process local
// models (local_fakes_test.go): a speech model that transcribes the
// recording or streams, and a language model. A shortcut starts the
// session, another stops it (or Escape cancels it), and the text lands in
// the paste log and the history.

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/dictation"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models/modelstest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// sessionApp is the app over the fake helper process, its post queue
// pumped by the test.
type sessionApp struct {
	*app
	t        *testing.T
	queue    chan func()
	pasteLog string
}

// newSessionApp starts the app with helper options opts (helpertest),
// the settings set changes and the local models svc (nil: none).
func newSessionApp(t *testing.T, opts string, set func(*settings.Settings), svc local.Services) *sessionApp {
	t.Helper()
	return newSessionAppIn(t, t.TempDir(), opts, set, svc)
}

// newSessionAppIn starts the app over dir, which an earlier app may have used.
func newSessionAppIn(t *testing.T, dir, opts string, set func(*settings.Settings), svc local.Services) *sessionApp {
	t.Helper()
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	lib, err := openLibrary(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(lib.close)
	if err := lib.settings.Update(context.Background(), func(s *settings.Settings) {
		// One chat request per Rewrite in these scenarios; a test turns the polish pass on in set.
		s.Features.Rewrite.PolishInstruction = false
		set(s)
	}); err != nil {
		t.Fatal(err)
	}
	if svc == nil {
		svc = local.NotInstalled{}
	}
	if real, ok := svc.(realLocal); ok {
		// The app's own local models (the Library and its runtimes),
		// these installed: seeded in its library, or a real library's.
		if real.hub != "" {
			testHubs.Store(lib.store.Dir(), real.hub)
			t.Cleanup(func() { testHubs.Delete(lib.store.Dir()) })
		} else if err := modelstest.Seed(filepath.Join(lib.store.Dir(), "hub"), real.installed...); err != nil {
			t.Fatal(err)
		}
	} else {
		old := newLocalServices
		newLocalServices = func(*app) local.Services { return svc }
		t.Cleanup(func() { newLocalServices = old })
	}
	pasteLog := filepath.Join(t.TempDir(), "paste.jsonl")
	a := newApp(lib, &helperHost{bin: self, env: helpertest.Env("frame-ms=20," + helpertest.Opt("paste-log", pasteLog) + "," + opts)})
	a.measureHook = guessText
	s := &sessionApp{app: a, t: t, queue: make(chan func(), 4096), pasteLog: pasteLog}
	a.copyText = func(string) error { return nil } // the real clipboard blocks without a UI session
	a.postQueue = func(fn func()) { s.queue <- fn }
	a.muteJournal = outputJournal(t.TempDir(), "") // as main.go: the helper's claims survive its crash
	a.connectHelper()
	a.startHelper()
	t.Cleanup(func() {
		a.quit()
		// Let the session's goroutines finish posting into the queue.
		for {
			select {
			case fn := <-s.queue:
				fn()
			case <-time.After(50 * time.Millisecond):
				return
			}
		}
	})
	s.pump("the helper", func() bool { return a.helperStatus().State == helper.Ready })
	return s
}

// realLocal makes newSessionApp keep the app's own local models, with
// the models installed (modelstest.Seed), or a real model library's.
type realLocal struct {
	local.NotInstalled
	installed []string
	hub       string // the library of real models (realHub, eval_e2e_test.go): read, never written
}

// pump runs posted functions until cond holds.
func (s *sessionApp) pump(what string, cond func() bool) {
	s.t.Helper()
	deadline := time.After(10 * time.Second)
	for !cond() {
		select {
		case fn := <-s.queue:
			fn()
		case <-deadline:
			s.t.Fatalf("timed out waiting for %s (session %s %+v)", what, s.sess.State, s.sess.Problem)
		}
	}
}

// drain serves the queue for d: a wait during which nothing is
// expected, with the posts that do come still run, so an action with an
// asynchronous effect (a session's stop) has landed before a negative
// assertion.
func (s *sessionApp) drain(d time.Duration) {
	s.t.Helper()
	deadline := time.After(d)
	for {
		select {
		case fn := <-s.queue:
			fn()
		case <-deadline:
			return
		}
	}
}

// speak lets the recording run past MinRecording, as a user saying the
// instruction does (a shorter one is dropped as too short).
func (s *sessionApp) speak() { s.drain(session.DefaultMinRecording + 100*time.Millisecond) }

// pasted is what the fake helper pasted.
func (s *sessionApp) pasted() []proto.PasteParams {
	data, _ := os.ReadFile(s.pasteLog)
	var out []proto.PasteParams
	for _, line := range strings.Split(strings.TrimSpace(string(data)), "\n") {
		if line == "" {
			continue
		}
		var p proto.PasteParams
		json.Unmarshal([]byte(line), &p)
		out = append(out, p)
	}
	return out
}

func (s *sessionApp) history() []store.Entry {
	es, err := s.lib.store.History().List(context.Background(), store.HistoryQuery{})
	if err != nil {
		s.t.Fatal(err)
	}
	return es
}

// script writes an events= script: hotkey events after delays.
func script(t *testing.T, lines ...string) string {
	p := filepath.Join(t.TempDir(), "events.jsonl")
	if err := os.WriteFile(p, []byte(strings.Join(lines, "\n")+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	return helpertest.Opt("events", p)
}

func hotkeyLine(afterMS int, binding, phase string) string {
	front := helpertest.Apps["com.tinyspeck.slackmacgap"]
	b, _ := json.Marshal(helpertest.Script{AfterMS: afterMS, Method: proto.MethodHotkeyEvent,
		Params: mustJSON(proto.HotkeyEventParams{Binding: binding, Phase: phase, Behavior: proto.BehaviorTap, T: 1, Front: &front})})
	return string(b)
}

func mustJSON(v any) json.RawMessage { b, _ := json.Marshal(v); return b }

// fileSetup is a speech model that transcribes recordings (asrText)
// and chat as the language model; the settings need nothing (set is a
// no-op, for the tests that change their own).
func fileSetup(t *testing.T, asrText string, chat *fakeChat) (func(*settings.Settings), *fakeLocal, *fakeTranscriptions) {
	tr := &fakeTranscriptions{text: asrText}
	return func(*settings.Settings) {}, withChat(&fakeLocal{ASRP: tr}, chat), tr
}

// TestSessionEndToEnd: fn, speak, fn: the cleaned-up text is pasted into
// the app that was in front, kept in the history, and ⌃⌘V pastes it again.
// The clean-up asks with no temperature: the service's default.
func TestSessionEndToEnd(t *testing.T) {
	chat := &fakeChat{text: "Hello, VoxtNew."}
	set, keys, tr := fileSetup(t, "hello aura link", chat)
	ev := script(t,
		hotkeyLine(0, "transcribe/0", proto.PhaseTrigger),
		hotkeyLine(400, "transcribe/0", proto.PhaseTrigger),
		hotkeyLine(1500, "paste-last", proto.PhaseTrigger),
	)
	a := newSessionApp(t, ev, func(s *settings.Settings) {
		set(s)
		s.Features.Transcribe.Prompt = "Keep it short."
	}, keys)
	var modes []overlayMode
	seen := func() {
		if (len(modes) == 0 && a.ov.mode != ovHidden) || len(modes) > 0 && modes[len(modes)-1] != a.ov.mode {
			modes = append(modes, a.ov.mode)
		}
	}
	a.pump("the recording", func() bool { seen(); return a.sess.State == session.Recording })
	if !strings.Contains(a.hotkeysSent, `"active":true`) {
		t.Errorf("not active while recording: %s", a.hotkeysSent)
	}
	a.pump("the end", func() bool { seen(); return a.sess.State.Ended() })
	end := a.sess
	if end.State != session.Done || end.Result != "Hello, VoxtNew." || end.Raw != "hello aura link" || !end.Inserted || end.Target.Name != "Slack" {
		t.Fatalf("end %+v", end)
	}
	if got := fmt.Sprint(modes); got != "[recording working hidden]" { // nothing after the insert
		t.Errorf("overlay modes %s", got)
	}
	a.pump("the second paste", func() bool { return len(a.pasted()) == 2 })
	p := a.pasted()
	if p[0].Text != "Hello, VoxtNew." || p[0].TargetPID != 812 || p[1].Text != "Hello, VoxtNew." {
		t.Errorf("pasted %+v", p)
	}
	if strings.Contains(a.hotkeysSent, `"active":true`) {
		t.Errorf("still active: %s", a.hotkeysSent)
	}
	es := a.history()
	if len(es) != 1 || es[0].Result != "Hello, VoxtNew." || es[0].RawText != "hello aura link" || es[0].ASRProvider != fakeASRModel.ID ||
		es[0].LLMProvider != fakeLLMModel.ID || es[0].LLMModel != fakeLLMModel.ID || es[0].Delivery != "insert" || es[0].AppName != "Slack" || es[0].AudioMS < 300 {
		t.Errorf("history %+v", es)
	}
	if calls, size := tr.uploads(); calls != 1 || size < 9000 {
		t.Errorf("uploads %d, %d bytes", calls, size)
	}
	reqs := chat.requests()
	if len(reqs) != 1 {
		t.Fatalf("%d chats", len(reqs))
	}
	msgs, _ := reqs[0]["messages"].([]any)
	sys, _ := msgs[0].(map[string]any)["content"].(string)
	user, _ := msgs[len(msgs)-1].(map[string]any)["content"].(string) // after the system prompt, with no example turn
	if len(msgs) != 2 || !strings.Contains(sys, "Keep it short.") || strings.Contains(sys, "hello aura link") || user != "<input>\nhello aura link\n</input>" ||
		reqs[0]["temperature"] != nil {
		t.Errorf("chat %v", reqs[0])
	}
}

// TestSessionReturnFinishes: Return takes the same stop path as the
// transcription shortcut, with Voxt or another app in front, and the
// finishing key is not posted again after the text is inserted.
func TestSessionReturnFinishes(t *testing.T) {
	voxt := proto.App{PID: os.Getpid(), BundleID: selfBundleID, Name: "Voxt"}
	other := helpertest.Apps["com.tinyspeck.slackmacgap"]
	for _, front := range []proto.App{voxt, other} {
		t.Run(front.Name, func(t *testing.T) {
			chat := &fakeChat{text: "Finished sentence."}
			set, keys, _ := fileSetup(t, "finished sentence", chat)
			ev := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger))
			a := newSessionApp(t, ev, set, keys)
			a.pump("the recording's audio", func() bool { return a.sess.State == session.Recording && len(a.sess.Levels) >= 5 })
			if !strings.Contains(a.hotkeysSent, `"id":"finish"`) {
				t.Fatal("Return is not bound while Transcribe records")
			}
			a.hotkeyFired(proto.HotkeyEventParams{Binding: "finish", Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Front: &front})
			a.pump("the recognition", func() bool { return a.sess.State != session.Recording })
			if a.sess.State != session.Recognizing {
				t.Fatalf("state after stop: %s, want recognizing", a.sess.State)
			}
			if strings.Contains(a.hotkeysSent, `"id":"finish"`) {
				t.Fatalf("helper still swallows Return while recognizing: %s", a.hotkeysSent)
			}
			a.pump("the end", func() bool { return a.sess.State.Ended() })
			if a.sess.State != session.Done || a.sess.Result != "Finished sentence." || !a.sess.Inserted {
				t.Fatalf("end %+v", a.sess)
			}
			if p := a.pasted(); len(p) != 1 || p[0].Text != "Finished sentence." || len(p[0].Press) != 0 {
				t.Errorf("pasted %+v", p)
			}
			if strings.Contains(a.hotkeysSent, `"id":"finish"`) {
				t.Errorf("Return is still bound after the session: %s", a.hotkeysSent)
			}
		})
	}
}

// TestSessionPasteLastOtherKeyKeepsRecording: Paste last's ordinary
// shortcut is not the Return finish binding, so it must not end dictation.
func TestSessionPasteLastOtherKeyKeepsRecording(t *testing.T) {
	set, keys, _ := fileSetup(t, "still recording", &fakeChat{text: "unused"})
	ev := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger))
	a := newSessionApp(t, ev, set, keys)
	a.pump("the recording", func() bool { return a.sess.State == session.Recording })
	a.hotkeyFired(proto.HotkeyEventParams{Binding: "paste-last", Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Generation: a.hotkeyGen})
	a.drain(250 * time.Millisecond)
	if a.sess.State != session.Recording {
		t.Fatalf("Paste last on its ordinary shortcut stopped dictation: %+v", a.sess)
	}
}

// TestSessionHotkeyConfigureTimeoutRetries: a configuration whose reply
// times out is sent again, so its events do not stay stale and get dropped.
func TestSessionHotkeyConfigureTimeoutRetries(t *testing.T) {
	a := newSessionApp(t, "delay=hotkey.configure:5100", func(*settings.Settings) {}, nil)
	first := a.hotkeyGen
	a.pump("a hotkey.configure retry", func() bool { return a.hotkeyGen > first })
}

// TestSessionStaleFinishEvent: a Return event the helper decided under a
// dictation's old configuration (S1 ended another way before the event
// arrived) must not stop the next dictation (S2), whichever binding
// Return has: Finish, Paste last, or the feature shortcut. Only an event
// from the current configuration acts.
func TestSessionStaleFinishEvent(t *testing.T) {
	for _, tc := range []struct {
		name    string
		set     func(*settings.Settings)
		binding string
	}{
		{name: "finish", binding: "finish"},
		{name: "paste last on Return", set: func(s *settings.Settings) {
			s.Features.PasteLast = settings.Hotkey{Keys: "Return", Trigger: settings.TriggerTap}
		}, binding: "paste-last"},
		{name: "shortcut on Return", set: func(s *settings.Settings) {
			s.Features.Transcribe.Hotkeys = []settings.Hotkey{{Keys: "Return", Trigger: settings.TriggerTap}}
		}, binding: "transcribe/0"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			chat := &fakeChat{text: "Finished sentence."}
			set, keys, _ := fileSetup(t, "finished sentence", chat)
			ev := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger))
			a := newSessionApp(t, ev, func(s *settings.Settings) {
				set(s)
				if tc.set != nil {
					tc.set(s)
				}
			}, keys)
			a.pump("the recording", func() bool { return a.sess.State == session.Recording })
			s1 := a.sess.ID
			stale := proto.HotkeyEventParams{Binding: tc.binding, Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Generation: a.hotkeyGen}
			a.stopSession()
			a.pump("the first session's end", func() bool { return a.sess.State.Ended() })
			a.hotkeyFired(proto.HotkeyEventParams{Binding: "transcribe/0", Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap})
			a.pump("the second recording", func() bool { return a.sess.State == session.Recording })
			if a.sess.ID == s1 {
				t.Fatal("the second dictation did not start")
			}
			a.hotkeyFired(stale)
			a.drain(250 * time.Millisecond) // a wrongly accepted stop lands asynchronously
			if a.sess.State != session.Recording {
				t.Fatalf("a Return event from the first dictation's configuration stopped the second: %+v", a.sess)
			}
			// An event from the current configuration still finishes it.
			a.hotkeyFired(proto.HotkeyEventParams{Binding: tc.binding, Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Generation: a.hotkeyGen})
			a.pump("the second session's end", func() bool { return a.sess.State.Ended() })
		})
	}
}

// TestStopShortcutAfterOverlaySync: redrawing the overlay while recording
// sends no new hotkey configuration, so the stop tap the helper decided
// under the current one is not dropped as stale. The configuration's key
// held the cancel binding's address, which changed on every sync.
func TestStopShortcutAfterOverlaySync(t *testing.T) {
	set, keys, _ := fileSetup(t, "hello", &fakeChat{text: "Hello."})
	a := newSessionApp(t, script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger)), set, keys)
	a.pump("the recording", func() bool { return a.sess.State == session.Recording })
	if a.hotkeyPlan().Cancel == nil {
		t.Fatal("no cancel binding: the configuration has no pointer to compare")
	}
	generation := a.hotkeyGen
	a.overlaySync()
	if a.hotkeyGen != generation {
		t.Fatalf("an unchanged configuration was sent again: generation %d, was %d", a.hotkeyGen, generation)
	}
	a.hotkeyFired(proto.HotkeyEventParams{Binding: "transcribe/0", Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Generation: generation})
	a.pump("the end", func() bool { return a.sess.State.Ended() })
}

// TestIdleStartAcceptedWhileDeactivateConfigureInFlight: right after a
// session ends, syncHotkeys sends active=false with a higher hotkeyGen. A
// Right Option tap decided by the helper just before that configure lands
// must still start a new recording while idle, instead of being dropped.
func TestIdleStartAcceptedWhileDeactivateConfigureInFlight(t *testing.T) {
	set, keys, _ := fileSetup(t, "hello", &fakeChat{text: "Hello."})
	ev := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger))
	a := newSessionApp(t, ev, set, keys)
	a.pump("first recording", func() bool { return a.sess.State == session.Recording })
	s1 := a.sess.ID
	genDuringS1 := a.hotkeyGen
	a.stopSession()
	a.pump("first session ended", func() bool { return a.sess.State.Ended() })
	if a.hotkeyGen <= genDuringS1 {
		t.Fatalf("expected hotkeyGen to advance on session end: got %d, was %d", a.hotkeyGen, genDuringS1)
	}
	// Helper fires transcribe/0 tagged with genDuringS1 before active=false arrives.
	a.hotkeyFired(proto.HotkeyEventParams{Binding: "transcribe/0", Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Generation: genDuringS1})
	a.pump("second recording", func() bool { return a.sess.State == session.Recording && a.sess.ID != s1 })
}

// TestSessionStreamingCard: a streaming model shows its partial while
// recording; with the answer card on, the result waits in the card,
// whose Insert pastes it.
func TestSessionStreamingCard(t *testing.T) {
	ev := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger), hotkeyLine(600, "transcribe/0", proto.PhaseTrigger))
	a := newSessionApp(t, "readonly,"+ev, func(s *settings.Settings) {
		s.Features.Transcribe.Enhance, s.Features.Transcribe.ShowCard = false, true
	}, &fakeLocal{ASRP: fakeStreamer{final: "你好，VoxtNew"}})
	partial := false
	a.pump("the end", func() bool {
		partial = partial || a.sess.State == session.Recording && a.sess.Partial == "hello" && a.ov.mode == ovRecording
		return a.sess.State.Ended()
	})
	if !partial {
		t.Error("no partial while recording")
	}
	end := a.sess
	if end.State != session.Done || end.Result != "你好，VoxtNew" || end.Inserted || !end.Card || a.ov.mode != ovAnswer || !a.answer.open {
		t.Fatalf("end %+v, overlay %s", end, a.ov.mode)
	}
	if len(a.pasted()) != 0 {
		t.Fatalf("pasted %+v", a.pasted())
	}
	if !strings.Contains(a.hotkeysSent, `"active":true`) {
		t.Error("Escape should close the card")
	}
	a.insertAnswer()
	a.pump("the insert", func() bool { return !a.answer.open })
	if p := a.pasted(); len(p) != 1 || p[0].Text != "你好，VoxtNew" {
		t.Errorf("pasted %+v", p)
	}
	a.pump("the history", func() bool {
		es := a.history()
		return len(es) == 1 && es[0].Delivery == "insert"
	})
	if e := a.history()[0]; e.AppName != "Slack" || e.InsertedBundle != "" || e.InsertedName != "" {
		t.Errorf("inserted into the start app: %+v", e)
	}
	if a.ov.mode != ovHidden {
		t.Errorf("overlay %s", a.ov.mode)
	}
}

// TestSessionEscapeAndFailures: the cancel key ends the session without
// pasting, but the recording stays in History for Retry (one accidental
// press must not lose what was said); while nothing records, the cancel
// key does nothing. A failing language model inserts the text as
// recognised with a warning.
func TestSessionEscapeAndFailures(t *testing.T) {
	t.Run("cancel keeps the recording", func(t *testing.T) {
		chat := &fakeChat{text: "Hello there."}
		set, keys, tr := fileSetup(t, "hello there", chat)
		ev := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger), hotkeyLine(500, proto.HotkeyCancel, proto.PhaseTrigger))
		a := newSessionApp(t, ev, set, keys)
		a.pump("the end", func() bool { return a.sess.State.Ended() })
		if a.sess.State != session.Cancelled || a.ov.mode != ovHidden || len(a.pasted()) != 0 {
			t.Fatalf("end %+v, overlay %s, pasted %+v", a.sess, a.ov.mode, a.pasted())
		}
		if calls, _ := tr.uploads(); calls != 0 {
			t.Errorf("a cancel sends nothing to the speech model: %d uploads", calls)
		}
		es := a.history()
		if len(es) != 1 || es[0].Status != store.StatusCancelled || es[0].Audio == "" || es[0].AudioMS < 300 {
			t.Fatalf("the cancelled recording must stay in History for Retry: %+v", es)
		}
		a.retryEntry(es[0])
		a.pump("the retry", func() bool { return a.hist.retry.id == "" })
		es = a.history()
		if len(es) != 1 || es[0].Status != store.StatusDone || es[0].Result != "Hello there." || len(a.pasted()) != 0 {
			t.Fatalf("Retry must recover the cancelled recording without inserting: %+v, pasted %+v", es, a.pasted())
		}
		// While nothing records, the cancel key does nothing.
		front := helpertest.Apps["com.tinyspeck.slackmacgap"]
		a.hotkeyFired(proto.HotkeyEventParams{Binding: proto.HotkeyCancel, Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Front: &front})
		if a.sess.State != session.Cancelled || len(a.history()) != 1 {
			t.Errorf("the cancel key acted while idle: %+v, history %+v", a.sess, a.history())
		}
	})
	t.Run("cancel refreshes open History and Home", func(t *testing.T) {
		drain := func(a *sessionApp) {
			for {
				select {
				case fn := <-a.queue:
					fn()
				default:
					return
				}
			}
		}
		t.Run("open History page", func(t *testing.T) {
			set, keys, _ := fileSetup(t, "hello there", &fakeChat{text: "Hello there."})
			ev := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger), hotkeyLine(500, proto.HotkeyCancel, proto.PhaseTrigger))
			a := newSessionApp(t, ev, set, keys)
			tt := ui.NewTester(a.view, windowWidth, windowHeight)
			a.navigate("/history")
			frames(tt)
			drain(a)
			frames(tt)
			if len(a.hist.list) != 0 || !has(tt, "No transcriptions yet") {
				t.Fatalf("initial history: %+v, texts %q", a.hist.list, firstTexts(tt))
			}
			a.pump("the end", func() bool { return a.sess.State.Ended() })
			drain(a)
			frames(tt)
			if len(a.hist.list) != 1 || a.hist.list[0].Status != store.StatusCancelled {
				t.Fatalf("open History did not refresh after cancel: %+v", a.hist.list)
			}
			if !has(tt, "No text") || !has(tt, "Retry") || !has(tt, "1 entry") {
				t.Errorf("open History missing No text/Retry/1 entry: %q", firstTexts(tt))
			}
			if !a.hm.stale {
				t.Error("Home was not marked stale after cancel")
			}
		})
		t.Run("open Home and stale History", func(t *testing.T) {
			set, keys, _ := fileSetup(t, "hello there", &fakeChat{text: "Hello there."})
			ev := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger), hotkeyLine(500, proto.HotkeyCancel, proto.PhaseTrigger))
			a := newSessionApp(t, ev, func(s *settings.Settings) {
				set(s)
				s.History.KeepCount = 50
			}, keys)
			base := time.Now()
			midnight := time.Date(base.Year(), base.Month(), base.Day(), 0, 0, 0, 0, base.Location())
			for i := range 50 {
				createdAt := midnight
				if base.Sub(midnight) >= 100*time.Millisecond {
					createdAt = base.Add(-time.Duration(i+1) * time.Millisecond)
				}
				if err := a.lib.store.History().Put(context.Background(), store.Entry{
					ID: fmt.Sprintf("01DONEBEFORE000000000000%02d", i), Kind: store.KindTranscribe, Status: store.StatusDone,
					CreatedAt: createdAt, Result: fmt.Sprintf("Earlier result %d.", i),
				}); err != nil {
					t.Fatal(err)
				}
			}
			tt := ui.NewTester(a.view, windowWidth, windowHeight)
			a.navigate("/history")
			frames(tt)
			drain(a)
			a.navigate("/home")
			frames(tt)
			drain(a)
			frames(tt)
			if !a.hm.read {
				t.Fatal("Home did not finish its initial history read")
			}
			genBefore := a.hm.gen
			a.pump("the end", func() bool { return a.sess.State.Ended() })
			a.pump("Home post-prune refresh", func() bool { return a.hm.gen > genBefore })
			drain(a)
			frames(tt)
			if a.hm.gen <= genBefore {
				t.Fatalf("Home did not refresh after cancel: gen %d -> %d", genBefore, a.hm.gen)
			}

			if !a.hist.stale {
				t.Error("History was not marked stale while on Home")
			}
			a.navigate("/history")
			frames(tt)
			drain(a)
			frames(tt)
			if len(a.hist.list) != 50 || a.hist.list[0].Status != store.StatusCancelled || a.hist.stale {
				t.Fatalf("History did not reload on return: len=%d stale=%v first=%+v", len(a.hist.list), a.hist.stale, a.hist.list[0])
			}
		})
		t.Run("cancel with KeepHistory off", func(t *testing.T) {
			set, keys, _ := fileSetup(t, "hello there", &fakeChat{text: "Hello there."})
			ev := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger), hotkeyLine(500, proto.HotkeyCancel, proto.PhaseTrigger))
			a := newSessionApp(t, ev, func(s *settings.Settings) {
				set(s)
				s.Privacy.KeepHistory = false
			}, keys)
			tt := ui.NewTester(a.view, windowWidth, windowHeight)
			a.navigate("/history")
			frames(tt)
			drain(a)
			a.pump("the end", func() bool { return a.sess.State.Ended() })
			drain(a)
			frames(tt)
			if a.sess.State != session.Cancelled || len(a.history()) != 0 || len(a.hist.list) != 0 || !a.hm.stale {
				t.Fatalf("cancel with KeepHistory off: state=%s store=%d view=%d hm.stale=%v", a.sess.State, len(a.history()), len(a.hist.list), a.hm.stale)
			}
		})
		t.Run("rewrite cancel on History All tab", func(t *testing.T) {
			set, keys, _ := fileSetup(t, "make it shorter", &fakeChat{text: "Short."})
			ev := script(t, hotkeyLine(0, "rewrite/0", proto.PhaseTrigger), hotkeyLine(500, proto.HotkeyCancel, proto.PhaseTrigger))
			a := newSessionApp(t, ev, set, keys)
			tt := ui.NewTester(a.view, windowWidth, windowHeight)
			a.navigate("/history")
			a.histUI.tab = len(store.Kinds)
			frames(tt)
			drain(a)
			a.pump("the end", func() bool { return a.sess.State.Ended() })
			drain(a)
			frames(tt)
			if len(a.hist.list) != 1 || a.hist.list[0].Kind != store.KindRewrite || a.hist.list[0].Status != store.StatusCancelled {
				t.Fatalf("All tab after rewrite cancel: %+v", a.hist.list)
			}
		})
	})
	t.Run("llm fails", func(t *testing.T) {
		chat := &fakeChat{status: 500}
		set, keys, _ := fileSetup(t, "hello there", chat)
		ev := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger), hotkeyLine(400, "transcribe/0", proto.PhaseTrigger))
		a := newSessionApp(t, ev, set, keys)
		a.pump("the end", func() bool { return a.sess.State.Ended() })
		if a.sess.State != session.Done || a.sess.Result != "hello there" || a.sess.Problem == nil || a.sess.Problem.Code != session.ProblemLLM {
			t.Fatalf("end %+v", a.sess)
		}
		if p := a.pasted(); len(p) != 1 || p[0].Text != "hello there" {
			t.Errorf("pasted %+v", p)
		}
		if a.notice == nil || !a.notice.warn || a.ov.mode != ovNotice || a.notice.text != "The language model failed, so the recognised text was inserted." {
			t.Errorf("notice %+v, overlay %s", a.notice, a.ov.mode)
		}
		if es := a.history(); len(es) != 1 || es[0].Error == "" || es[0].Status != store.StatusDone {
			t.Errorf("history %+v", es)
		}
	})
	t.Run("no speech model", func(t *testing.T) {
		ev := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger))
		a := newSessionApp(t, ev, func(*settings.Settings) {}, nil)
		a.pump("the notice", func() bool { return a.notice != nil })
		if a.sess.State != session.Idle || a.notice.action != actionModels || a.notice.text != "No speech model is installed." || a.ov.mode != ovNotice {
			t.Errorf("session %s, notice %+v", a.sess.State, a.notice)
		}
		a.noticeAction(a.notice.action)
		if a.shownPath() != modelsPath || a.ov.mode != ovHidden {
			t.Errorf("went to %s, overlay %s", a.router.Path(), a.ov.mode)
		}
	})
	t.Run("microphone denied", func(t *testing.T) {
		chat := &fakeChat{text: "x"}
		set, keys, _ := fileSetup(t, "x", chat)
		ev := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger))
		a := newSessionApp(t, "deny-mic,"+ev, set, keys)
		a.pump("the end", func() bool { return a.sess.State.Ended() })
		if a.sess.State != session.Failed || a.sess.Problem.Code != session.ProblemMicrophone || a.notice == nil || a.notice.action != actionPermissions {
			t.Errorf("end %+v notice %+v", a.sess, a.notice)
		}
	})
}

// TestSessionLongPress: a long-press binding records while held.
func TestSessionLongPress(t *testing.T) {
	chat := &fakeChat{text: "held"}
	set, keys, _ := fileSetup(t, "held", chat)
	ev := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseDown), hotkeyLine(500, "transcribe/0", proto.PhaseUp))
	a := newSessionApp(t, ev, func(s *settings.Settings) {
		set(s)
		s.Features.Transcribe.Hotkeys = []settings.Hotkey{{Keys: "RightCommand", Trigger: settings.TriggerLong}}
	}, keys)
	a.pump("the recording", func() bool { return a.sess.State == session.Recording })
	if a.sess.HoldBinding != "transcribe/0" {
		t.Errorf("hold %q", a.sess.HoldBinding)
	}
	a.pump("the end", func() bool { return a.sess.State.Ended() })
	if a.sess.State != session.Done || a.sess.Result != "held" || a.sess.Timings.Audio < 300*time.Millisecond {
		t.Errorf("end %+v", a.sess)
	}
}

// chatMessages are a chat request's messages: role and content.
func chatMessages(req map[string]any) [][2]string {
	var out [][2]string
	msgs, _ := req["messages"].([]any)
	for _, m := range msgs {
		mm, _ := m.(map[string]any)
		role, _ := mm["role"].(string)
		content, _ := mm["content"].(string)
		out = append(out, [2]string{role, content})
	}
	return out
}

// TestSessionSystemDictation: with no speech model downloaded, Transcribe
// hears through System dictation (the helper's speech.*) in the user's
// main language: its partial shows while recording and its text is
// pasted. When it hears nothing, Voxt says so and pastes nothing. A main
// language macOS has no on-device model for fails the session with words
// that say so.
func TestSessionSystemDictation(t *testing.T) {
	keys := func(t *testing.T) string {
		return script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger), hotkeyLine(600, "transcribe/0", proto.PhaseTrigger))
	}
	t.Run("heard", func(t *testing.T) {
		a := newSessionApp(t, helpertest.Opt("speech", "你好 Voxt")+","+keys(t), func(s *settings.Settings) {
			s.Features.Transcribe.Enhance = false
			s.General.MainLanguage = "zh"
		}, nil)
		partial := false
		a.pump("the end", func() bool {
			partial = partial || a.sess.State == session.Recording && a.sess.Partial != ""
			return a.sess.State.Ended()
		})
		if end := a.sess; end.State != session.Done || end.Result != "你好 Voxt" || !end.Inserted || !partial {
			t.Fatalf("end %+v, a partial while recording: %v", end, partial)
		}
		if es := a.history(); len(es) != 1 || es[0].ASRProvider != dictation.ModelID {
			t.Errorf("history %+v", es)
		}
	})
	t.Run("nothing heard", func(t *testing.T) {
		a := newSessionApp(t, "speech,speech-empty,"+keys(t), func(s *settings.Settings) { s.Features.Transcribe.Enhance = false }, nil)
		a.pump("the end", func() bool { return a.sess.State.Ended() })
		if end := a.sess; end.State != session.Done || end.Result != "" || end.Inserted || end.Problem == nil || end.Problem.Code != session.ProblemNoSpeech {
			t.Fatalf("end %+v", end)
		}
		if p := a.pasted(); len(p) != 0 {
			t.Errorf("pasted %+v", p)
		}
		if a.notice == nil || !a.notice.warn || a.ov.mode != ovNotice || a.notice.text != "Nothing was heard." {
			t.Errorf("notice %+v, overlay %s", a.notice, a.ov.mode)
		}
		// The recording stays, for Retry.
		if es := a.history(); len(es) != 1 || es[0].Result != "" || es[0].Audio == "" {
			t.Errorf("history %+v", es)
		}
	})
	t.Run("no on-device model", func(t *testing.T) {
		a := newSessionApp(t, "speech,"+keys(t), func(s *settings.Settings) { s.General.MainLanguage = "fr" }, nil)
		a.pump("the end", func() bool { return a.sess.State.Ended() })
		if a.sess.State != session.Failed || a.notice == nil || !strings.Contains(a.notice.text, "cannot recognise your main language") {
			t.Fatalf("end %+v, notice %+v", a.sess, a.notice)
		}
	})
}

// TestSessionStopHotkeyKeepsStartMode: starting with one feature's shortcut
// and stopping with another's runs the first feature only.
func TestSessionStopHotkeyKeepsStartMode(t *testing.T) {
	chat := &fakeChat{text: "早上好，团队。"}
	set, keys, _ := fileSetup(t, "hello aura link", chat)
	ev := script(t,
		hotkeyLine(0, "translate/0", proto.PhaseTrigger),
		hotkeyLine(400, "transcribe/0", proto.PhaseTrigger),
	)
	a := newSessionApp(t, ev, func(s *settings.Settings) {
		set(s)
		s.Features.Translate.Target = "zh-Hans"
	}, keys)
	var kind store.Kind
	a.pump("the end", func() bool {
		if a.sess.State.Live() {
			kind = a.sess.Kind
		}
		return a.sess.State.Ended()
	})
	if kind != store.KindTranslate {
		t.Fatalf("recording kind %q", kind)
	}
	end := a.sess
	if end.Kind != store.KindTranslate || end.State != session.Done || end.Result != "早上好，团队。" {
		t.Fatalf("end %+v", end)
	}
	if es := a.history(); len(es) != 1 || es[0].Kind != store.KindTranslate {
		t.Errorf("history %+v", es)
	}
}

// TestSessionInputSwitches: the chosen microphone goes away after three
// frames; the next one in Settings → Audio's list records on, the pill
// names it for a moment, and the recognition hears both.
func TestSessionInputSwitches(t *testing.T) {
	set, keys, tr := fileSetup(t, "hello aura link", &fakeChat{text: "Hello."})
	ev := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger), hotkeyLine(900, "transcribe/0", proto.PhaseTrigger))
	a := newSessionApp(t, ev, func(s *settings.Settings) {
		set(s)
		s.Audio.Devices = []string{"lost", "AirPodsPro:input"}
	}, keys)
	a.pump("the switch", func() bool { return a.sess.Switched == 1 })
	if s := a.sess; s.Device != "AirPods Pro" || s.State != session.Recording {
		t.Fatalf("after the switch %+v", s)
	}
	if text, _ := pillLine(a.pillSession()); text != "Switched the microphone to AirPods Pro. Recording continues." {
		t.Errorf("the pill says %q", text)
	}
	a.pump("the end", func() bool { return a.sess.State.Ended() })
	if end := a.sess; end.State != session.Done || end.Switched != 1 {
		t.Fatalf("end %+v", end)
	}
	if calls, size := tr.uploads(); calls != 1 || size < 6*3200 { // more than the lost input's three 100 ms frames
		t.Errorf("uploads %d, %d bytes", calls, size)
	}
}

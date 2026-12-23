package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestDictionaryCandidate: Voxt 1.x's rule of a selection that is a term
// (SystemSelectionTextSupport.dictionaryCandidateTerm): trimmed, at most
// 5 words and 10 CJK characters in a row, with a letter or a digit; then
// one line, as every term.
func TestDictionaryCandidate(t *testing.T) {
	for _, c := range []struct{ selected, want string }{
		{"  Ghostty\n", "Ghostty"},
		{"Visual Studio Code Insiders Edition", "Visual Studio Code Insiders Edition"}, // 5 words
		{"one two three four five six", ""},
		{"通义千问大模型平台百炼", ""},                // 11 Han in a row
		{"通义千问大模型平台百", "通义千问大模型平台百"},       // 10
		{"通义千问 大模型平台百炼云", "通义千问 大模型平台百炼云"}, // the runs are 4 and 8
		{"ネットワークエンジニア", ""},                // 11 katakana, ー among them
		{"서울특별시 강남구", "서울특별시 강남구"},
		{"GPT-4o\nmini", "GPT-4o mini"},
		{"…", ""},
		{"", ""},
		{strings.Repeat("a", 81), ""}, // dict.Check: at most 80 characters
	} {
		if got := dictionaryCandidate(c.selected); got != c.want {
			t.Errorf("%q: %q, want %q", c.selected, got, c.want)
		}
	}
}

// TestSelectionToDictionary: in Dictionary mode, the transcribe shortcut
// with "Ghostty" selected adds it to the dictionary instead of recording,
// and the overlay says so; pressed again, the overlay says it is there
// already.
func TestSelectionToDictionary(t *testing.T) {
	set, keys, _ := fileSetup(t, "hello", &fakeChat{text: "Hello."})
	ev := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger), hotkeyLine(600, "transcribe/0", proto.PhaseTrigger))
	a := newSessionApp(t, helpertest.Opt("selection", "Ghostty")+","+ev, func(s *settings.Settings) {
		set(s)
		s.Features.Transcribe.SelectionAction = settings.SelectionDictionary
	}, keys)
	recorded := false
	notice := func(text string) func() bool {
		return func() bool {
			recorded = recorded || a.sess.State == session.Recording
			return a.notice != nil && a.notice.text == text
		}
	}
	a.pump("added", notice("Added to the dictionary: Ghostty"))
	a.pump("there already", notice("Already in the dictionary: Ghostty"))
	terms, err := a.lib.store.Dictionary().List(context.Background(), "")
	if err != nil || len(terms) != 1 || terms[0].Term != "Ghostty" || !terms[0].Enabled {
		t.Fatalf("terms %+v %v", terms, err)
	}
	if recorded || a.sess.ID != "" || len(a.history()) != 0 {
		t.Errorf("recorded: session %+v", a.sess)
	}
}

func checkSelectionProbe(t *testing.T, path string, front proto.App) {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	first, _, _ := strings.Cut(string(b), "\n")
	var probe proto.SelectionParams
	if err := json.Unmarshal([]byte(first), &probe); err != nil {
		t.Fatalf("decode probe %q: %v", first, err)
	}
	if front.PID <= 0 || probe.PID != front.PID || probe.AllowCopy || probe.CaretSettleMS == nil || *probe.CaretSettleMS != 0 {
		t.Errorf("want fast AX-only probe for PID %d, got %s", front.PID, first)
	}
}

func checkSelectionHotkeys(t *testing.T, a *sessionApp, active bool) {
	t.Helper()
	var cfg proto.HotkeyConfigureParams
	if err := json.Unmarshal([]byte(a.hotkeysSent), &cfg); err != nil || cfg.Active != active || active && cfg.Cancel == nil {
		t.Fatalf("want active=%v, got %s (%v)", active, a.hotkeysSent, err)
	}
}

// TestSelectionProbeNoSettle: both probing modes (Dictionary and Rewrite)
// send an explicit caretSettleMs of 0 on the wire and never enable copy:
// the read must answer inside selectionWait without touching the
// clipboard (#4469 review, #5324).
func TestSelectionProbeNoSettle(t *testing.T) {
	for _, action := range []string{settings.SelectionDictionary, settings.SelectionRewrite} {
		t.Run(action, func(t *testing.T) {
			set, keys, _ := fileSetup(t, "hello", &fakeChat{text: "Hello."})
			log := filepath.Join(t.TempDir(), "selection.jsonl")
			a := newSessionApp(t, helpertest.Opt("selection-log", log), func(s *settings.Settings) {
				set(s)
				s.Features.Transcribe.SelectionAction = action
			}, keys)
			front := helpertest.Apps["com.tinyspeck.slackmacgap"]
			tap(a, "transcribe/0", front)
			a.pump("the recording", func() bool { return a.sess.State == session.Recording })
			checkSelectionProbe(t, log, front)
		})
	}
}

// TestSelectionNotATermRecords: in Dictionary mode, the transcribe
// shortcut records as usual when the selection is a whole sentence, when
// only ⌘C would read it (never pressed for this), when nothing is
// selected, or when the dictionary is off; the dictionary stays empty.
func TestSelectionNotATermRecords(t *testing.T) {
	for _, c := range []struct {
		name, opts string
		off        bool
	}{
		{"a sentence", helpertest.Opt("selection", "Let's meet at the station after lunch tomorrow."), false},
		{"only by copy", helpertest.Opt("copy-selection", "Ghostty"), false},
		{"none", "", false},
		{"dictionary off", helpertest.Opt("selection", "Ghostty"), true},
	} {
		t.Run(c.name, func(t *testing.T) {
			set, keys, _ := fileSetup(t, "hello", &fakeChat{text: "Hello."})
			ev := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger))
			a := newSessionApp(t, strings.TrimPrefix(c.opts+","+ev, ","), func(s *settings.Settings) {
				set(s)
				s.Features.Transcribe.SelectionAction = settings.SelectionDictionary
				s.Dictionary.Enabled = !c.off
			}, keys)
			a.pump("the recording", func() bool { return a.sess.State == session.Recording })
			if terms, _ := a.lib.store.Dictionary().List(context.Background(), ""); len(terms) != 0 || a.sess.Kind != store.KindTranscribe {
				t.Errorf("terms %+v, session %s", terms, a.sess.Kind)
			}
		})
	}
}

// TestTranscribeDefaultIgnoresSelection: with default settings and the
// dictionary enabled, pressing the Transcribe shortcut with short text
// selected starts Transcribe instead of adding to the dictionary (#4878).
func TestTranscribeDefaultIgnoresSelection(t *testing.T) {
	set, keys, _ := fileSetup(t, "hello", &fakeChat{text: "Hello."})
	logPath := filepath.Join(t.TempDir(), "selection.jsonl")
	ev := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger))
	a := newSessionApp(t, helpertest.Opt("selection", "Ghostty")+","+helpertest.Opt("selection-log", logPath)+","+ev, set, keys)
	a.pump("recording or dictionary notice", func() bool {
		return a.sess.State == session.Recording || a.notice != nil
	})
	if a.sess.State != session.Recording || a.sess.Kind != store.KindTranscribe {
		t.Fatalf("state=%s kind=%s notice=%+v, want Transcribe recording", a.sess.State, a.sess.Kind, a.notice)
	}
	if terms, err := a.lib.store.Dictionary().List(context.Background(), ""); err != nil || len(terms) != 0 {
		t.Errorf("dictionary mutated: %+v %v", terms, err)
	}
	if data, err := os.ReadFile(logPath); err == nil && len(strings.TrimSpace(string(data))) > 0 {
		t.Errorf("default Transcribe probed selection: %s", data)
	}
}

// Hold cancellation in Close so the manager still reports Recording
// while the new slot settles its shortcuts.
type slotSwitchStreamer struct {
	fakeStreamer
	release <-chan struct{}
}

func (s slotSwitchStreamer) Open(ctx context.Context, req asr.StreamRequest) (asr.Stream, error) {
	stream, err := s.fakeStreamer.Open(ctx, req)
	if err != nil {
		return nil, err
	}
	return slotSwitchStream{stream, s.release}, nil
}

type slotSwitchStream struct {
	asr.Stream
	release <-chan struct{}
}

func (s slotSwitchStream) Close() {
	<-s.release
	s.Stream.Close()
}

// TestTranscribeSelectionActionModes exercises Rewrite routing (including
// with Dictionary disabled and Strict shortcuts enabled), fallback to
// Transcribe on missing/copy-only/blank/timed-out/skipped/hidden cases,
// and long-press release / cancel races during the quick selection probe
// (#5324, #4878).
func TestTranscribeSelectionActionModes(t *testing.T) {
	t.Run("rewrite routes selection with dictionary off", func(t *testing.T) {
		chat := &fakeChat{text: "Let us meet at the station after lunch."}
		set, keys, _ := fileSetup(t, "make it formal", chat)
		const selected = "Let's meet at the station after lunch."
		logPath := filepath.Join(t.TempDir(), "selection.jsonl")
		a := newSessionApp(t, helpertest.Opt("selection", selected)+","+helpertest.Opt("selection-log", logPath), func(s *settings.Settings) {
			set(s)
			s.Dictionary.Enabled = false
			s.Features.Transcribe.SelectionAction = settings.SelectionRewrite
		}, keys)
		front := helpertest.Apps["com.tinyspeck.slackmacgap"]
		a.hotkeyFired(proto.HotkeyEventParams{Binding: "transcribe/0", Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Front: &front})
		a.pump("rewrite recording with selection", func() bool {
			return a.sess.State == session.Recording && a.sess.Kind == store.KindRewrite && a.sess.Selection == selected && len(a.sess.Levels) >= 5
		})
		if !a.box.open {
			t.Fatal("Rewrite box did not open")
		}
		a.hotkeyFired(proto.HotkeyEventParams{Binding: "transcribe/0", Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Front: &front})
		a.pump("rewrite done", func() bool { return a.sess.State.Ended() })
		if a.sess.State != session.Done || a.sess.Kind != store.KindRewrite || a.sess.Result != "Let us meet at the station after lunch." || !a.answer.open {
			t.Fatalf("end=%+v answer=%+v", a.sess, a.answer)
		}
		checkSelectionProbe(t, logPath, front)
		if terms, _ := a.lib.store.Dictionary().List(context.Background(), ""); len(terms) != 0 {
			t.Errorf("dictionary mutated: %+v", terms)
		}
	})

	for _, tc := range []struct {
		name        string
		duringProbe bool
	}{
		{"rewrite falls back beside a streaming answer", false},
		{"rewrite race: answer backgrounds during probe", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			set, keys, _ := fileSetup(t, "dictated", &fakeChat{text: "An answer.", stall: true})
			a := newSessionApp(t, helpertest.Opt("selection", "Ghostty"), func(s *settings.Settings) {
				set(s)
				s.Features.Rewrite.ShowCard = true
				s.Features.Transcribe.Enhance = false
				s.Features.Transcribe.SelectionAction = settings.SelectionRewrite
			}, keys)
			idle := a.sess
			// Start without the input box so a new box would be observable.
			a.startSession(session.StartRequest{Kind: store.KindRewrite, Target: textEditApp, Text: &session.TextInput{Raw: "summarize"}})
			a.pump("streaming Rewrite", func() bool { return a.sess.CanStop() })
			if a.hotkeyPhase() != hotkey.Composing {
				t.Fatalf("phase = %v", a.hotkeyPhase())
			}
			var bgID string
			if tc.duringProbe {
				if !a.backgroundAnswer() {
					t.Fatal("could not background the streaming answer")
				}
				bgID = a.bgID
				a.sess = idle
				// Keep bgID so currentSession excludes the backgrounded snapshot.
				stream := a.bgSess
				a.bgSess = idle
				tap(a, "transcribe/0", textEditApp)
				a.bgSess = stream
				if a.selPress == nil {
					t.Fatal("selection probe did not start")
				}
			} else {
				bgID = a.sess.ID
				tap(a, "transcribe/0", textEditApp)
				if a.selPress != nil {
					t.Fatal("probed during a streaming answer")
				}
			}
			a.pump("recording beside the answer", func() bool {
				return a.selPress == nil && a.sess.State == session.Recording
			})
			if a.sess.Kind != store.KindTranscribe || a.box.open || a.bgID != bgID || !a.bgSess.State.Live() {
				t.Fatalf("kind=%s box=%v background=%q %s", a.sess.Kind, a.box.open, a.bgID, a.bgSess.State)
			}
			a.cancelSession()
			a.pump("recording cancelled", func() bool { return a.sess.State.Ended() })
			a.cancelCardSession()
			a.pump("stream cancelled", func() bool { return a.bgID == "" })
		})
	}

	t.Run("ended background answer leaves the new slot idle", func(t *testing.T) {
		set, keys, _ := fileSetup(t, "dictated", &fakeChat{text: "Answer", stall: true})
		a := newSessionApp(t, "", func(s *settings.Settings) {
			set(s)
			s.Features.Rewrite.ShowCard = true
			s.Features.Transcribe.Enhance = false
		}, keys)
		sessionsOn(a)
		a.startSession(session.StartRequest{Kind: store.KindRewrite, Target: textEditApp, Text: &session.TextInput{Raw: "summarize"}})
		a.pump("streaming Rewrite", func() bool { return a.sess.CanStop() })
		bgID := a.sess.ID
		a.sess.Rev-- // One foreground publication is still unread at the switch.
		a.newSession()
		if a.bgID != bgID || a.bgVisible() || a.sess.State != session.Idle || a.mgr.Current().Rev <= a.sess.Rev {
			t.Fatalf("switch did not park the newer snapshot: bg=%q slot=%d state=%s", a.bgID, a.slot, a.sess.State)
		}
		a.mgr.Cancel(bgID)
		a.pump("background answer ended", func() bool { return a.bgID == "" })
		if cur := a.currentSession(); cur.State != session.Idle || a.hotkeyPhase() != hotkey.Idle {
			t.Fatalf("ended answer still active: session=%q state=%s phase=%v", cur.ID, cur.State, a.hotkeyPhase())
		}
		checkSelectionHotkeys(t, a, false)
		tap(a, "transcribe/0", textEditApp)
		a.pump("recording in new slot", func() bool { return a.sess.State == session.Recording })
		if a.sess.Kind != store.KindTranscribe {
			t.Fatalf("started %s instead of Transcribe", a.sess.Kind)
		}
		a.cancelSession()
		a.pump("recording cancelled", func() bool { return a.sess.State.Ended() })
	})

	t.Run("switching away from a recording Rewrite box leaves the new slot idle", func(t *testing.T) {
		for _, published := range []bool{false, true} {
			gate, release := context.WithCancel(context.Background())
			svc := withChat(&fakeLocal{ASRP: slotSwitchStreamer{release: gate.Done()}}, &fakeChat{})
			a := newSessionApp(t, "", func(s *settings.Settings) {
				s.Features.Transcribe.Enhance = false
			}, svc)
			t.Cleanup(release)
			sessionsOn(a)
			tap(a, "rewrite/0", textEditApp)
			id, slot := a.box.session, a.slot
			if id == "" {
				t.Fatal("Rewrite did not start")
			}
			if published {
				a.pump("first Rewrite snapshot", func() bool { return a.sess.ID == id })
			}
			// A partial means the stream is open. Leave its publication queued.
			eventually(t, "newer recording snapshot", func() bool {
				s := a.mgr.Current()
				return s.ID == id && s.State == session.Recording && s.Partial != "" && s.Rev > a.sess.Rev
			})
			a.newSession()
			if cur := a.currentSession(); a.slot == slot || cur.State != session.Idle || a.hotkeyPhase() != hotkey.Idle {
				t.Fatalf("published=%v: slot=%d state=%s phase=%v", published, a.slot, cur.State, a.hotkeyPhase())
			}
			checkSelectionHotkeys(t, a, false)
			release()
			a.pump("Rewrite cancelled", func() bool { return a.sess.ID == id && a.sess.State == session.Cancelled })
			tap(a, "transcribe/0", textEditApp)
			a.pump("new Transcribe recording", func() bool {
				return a.sess.Kind == store.KindTranscribe && a.sess.State == session.Recording
			})
			a.cancelSession()
			a.pump("Transcribe cancelled", func() bool { return a.sess.State.Ended() })
		}
	})

	t.Run("rewrite race: switching Slack cards during probe drops the press", func(t *testing.T) {
		set, keys, tr := fileSetup(t, "summarize", &fakeChat{texts: []string{"one", "two"}})
		a := newSessionApp(t, helpertest.Opt("selection", chatA), func(s *settings.Settings) {
			set(s)
			s.Features.Rewrite.ShowCard = true
			s.Features.Transcribe.SelectionAction = settings.SelectionRewrite
		}, keys)
		sessionsOn(a)
		slack := helpertest.Apps["com.tinyspeck.slackmacgap"]
		rewriteSaid(t, a, tr, slack, "summarize", "one")
		slot1, card1 := a.slot, a.answer.id
		a.newSession()
		rewriteSaid(t, a, tr, slack, "polish", "two")
		slot2, card2 := a.slot, a.answer.id
		a.switchSession(slot1)
		if a.slot != slot1 || a.answer.id != card1 || card1 == card2 {
			t.Fatal("did not restore the first Slack card")
		}
		tap(a, "transcribe/0", slack)
		if a.selPress == nil {
			t.Fatal("selection probe did not start")
		}
		a.switchSession(slot2)
		a.pump("probe finished", func() bool { return a.selPress == nil })
		if a.slot != slot2 || !a.answer.open || a.answer.id != card2 || len(a.answer.turns) != 1 ||
			a.followUp != "" || a.box.session != "" || a.currentSession().State.Live() {
			t.Fatalf("slot=%d card=%q turns=%d follow-up=%q recording=%q state=%s",
				a.slot, a.answer.id, len(a.answer.turns), a.followUp, a.box.session, a.currentSession().State)
		}
	})

	t.Run("rewrite race: foreground recording starts during probe", func(t *testing.T) {
		set, keys, _ := fileSetup(t, "hello", &fakeChat{text: "Hello."})
		a := newSessionApp(t, helpertest.Opt("selection", "Ghostty"), func(s *settings.Settings) {
			set(s)
			s.Features.Transcribe.SelectionAction = settings.SelectionRewrite
		}, keys)
		tap(a, "transcribe/0", textEditApp)
		if a.selPress == nil {
			t.Fatal("selection probe did not start")
		}
		id, _ := a.startSessionID(session.StartRequest{Kind: store.KindTranscribe, Target: textEditApp})
		if cur := a.mgr.Current(); id == "" || cur.ID != id || cur.State != session.Recording || a.sess.State != session.Idle {
			t.Fatalf("expected unpublished recording, manager=%s UI=%s", cur.State, a.sess.State)
		}
		a.panel.selected = true
		a.pump("probe finished during recording", func() bool {
			return a.selPress == nil && a.sess.State == session.Recording
		})
		if a.box.open || !a.panel.selected || a.sess.ID != id || a.sess.State != session.Recording {
			t.Fatalf("foreground recording disturbed: id=%q state=%s box=%v panel=%v", a.sess.ID, a.sess.State, a.box.open, a.panel.selected)
		}
		a.cancelSession()
		a.pump("recording cancelled", func() bool { return a.sess.State.Ended() })
	})

	for _, tc := range []struct {
		name               string
		followUp, closeBox bool
	}{
		{"cancel fresh Rewrite before first snapshot", false, false},
		{"cancel Slack follow-up before first snapshot", true, false},
		{"close Rewrite box before first snapshot", false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			set, keys, tr := fileSetup(t, "summarize", &fakeChat{text: "one"})
			a := newSessionApp(t, helpertest.Opt("selection", chatA), func(s *settings.Settings) {
				set(s)
				s.Features.Rewrite.ShowCard = true
				s.Features.Transcribe.SelectionAction = settings.SelectionRewrite
			}, keys)
			slack := helpertest.Apps["com.tinyspeck.slackmacgap"]
			if tc.followUp {
				rewriteSaid(t, a, tr, slack, "summarize", "one")
				slackCardBack(t, a, "first answer")
			}
			tap(a, "transcribe/0", slack)
			if a.selPress == nil {
				t.Fatal("selection probe did not start")
			}
			a.pump("probe finished", func() bool { return a.selPress == nil })
			cur := a.currentSession()
			if cur.Kind != store.KindRewrite || cur.State != session.Recording || cur.ID != a.box.session || a.sess.State == session.Recording {
				t.Fatalf("expected unpublished Rewrite, box=%q manager=%s UI=%s", a.box.session, cur.State, a.sess.State)
			}
			if tc.followUp {
				if a.followUp == "" || a.followUp != a.answer.id {
					t.Fatal("not following up on the Slack card")
				}
			} else if a.sess.State != session.Idle {
				t.Fatalf("expected idle UI, got %s", a.sess.State)
			}
			if tc.closeBox {
				a.closeBox()
			} else {
				a.hotkeyFired(proto.HotkeyEventParams{Binding: proto.HotkeyCancel, Phase: proto.PhaseTrigger, Generation: a.hotkeyGen})
			}
			a.pump("Rewrite cancelled", func() bool { return a.sess.ID == cur.ID && a.sess.State.Ended() })
			if a.sess.State != session.Cancelled || a.answer.open != tc.followUp || !tc.followUp && a.box.open {
				t.Fatalf("after cancel: state=%s answer=%v box=%v", a.sess.State, a.answer.open, a.box.open)
			}
		})
	}

	t.Run("cancel before Slack follow-up completion is published", func(t *testing.T) {
		set, keys, tr := fileSetup(t, "summarize", &fakeChat{texts: []string{"one", "two"}})
		a := newSessionApp(t, helpertest.Opt("selection", chatA), func(s *settings.Settings) {
			set(s)
			s.Features.Rewrite.ShowCard = true
			s.Features.Transcribe.SelectionAction = settings.SelectionRewrite
		}, keys)
		slack := helpertest.Apps["com.tinyspeck.slackmacgap"]
		rewriteSaid(t, a, tr, slack, "summarize", "one")
		slackCardBack(t, a, "first answer")
		card := a.answer.id
		startSaying(a, tr, "transcribe/0", slack, "make it shorter")
		tap(a, "transcribe/0", slack)

		// Leave the follow-up's completion in the UI queue until after Cancel.
		eventually(t, "the manager finished the follow-up", func() bool {
			s := a.mgr.Current()
			return s.ID == a.sess.ID && s.State == session.Done && s.Rev > a.sess.Rev
		})
		if !a.answer.open || a.answer.id != card || a.followUp != card || !a.sess.State.Live() {
			t.Fatalf("not following up: card=%q follow-up=%q state=%s", a.answer.id, a.followUp, a.sess.State)
		}
		if cur := a.currentSession(); cur.ID != a.sess.ID || cur.Rev != a.sess.Rev || cur.State != a.sess.State {
			t.Errorf("current session read ahead: got %s/%d, want %s/%d", cur.State, cur.Rev, a.sess.State, a.sess.Rev)
		}
		a.hotkeyFired(proto.HotkeyEventParams{Binding: proto.HotkeyCancel, Phase: proto.PhaseTrigger, Generation: a.hotkeyGen})
		if !a.answer.open || a.answer.id != card || a.followUp != card {
			t.Fatal("Cancel discarded the card or its pending follow-up")
		}
		a.pump("follow-up published", func() bool { return a.sess.State == session.Done })
		if !a.answer.open || a.answer.conv != card || a.followUp != "" || len(a.answer.turns) != 2 || a.answer.turns[1].Answer.Content != "two" {
			t.Fatalf("follow-up=%q turns=%+v", a.followUp, a.answer.turns)
		}
	})

	t.Run("rewrite follows up in Slack with strict shortcuts", func(t *testing.T) {
		a, tr, path := rewriteSelecting(t, &fakeChat{texts: []string{"one", "two"}}, chatA, "summarize")
		slackCardBack(t, a, "first answer")
		a.updateSettings(func(s *settings.Settings) {
			s.Features.StrictShortcuts = true
			s.Features.Transcribe.SelectionAction = settings.SelectionRewrite
		})
		selectNow(t, path, chatB)
		slack := helpertest.Apps["com.tinyspeck.slackmacgap"]
		startSaying(a, tr, "transcribe/0", slack, "update it")
		if a.followUp == "" || !a.box.open || a.sess.Kind != store.KindRewrite ||
			a.startFeatureSession != a.box.session || a.startFeature != hotkey.Transcribe {
			t.Fatalf("follow-up=%q box=%q kind=%s shortcut=%s/%s", a.followUp, a.box.session, a.sess.Kind, a.startFeatureSession, a.startFeature)
		}
		for _, binding := range []string{"translate/0", "rewrite/0"} {
			tap(a, binding, slack)
			a.drain(100 * time.Millisecond)
			if a.sess.State != session.Recording {
				t.Fatalf("%s stopped the follow-up", binding)
			}
		}
		tap(a, "transcribe/0", slack)
		a.pump("follow-up done", func() bool { return a.sess.State.Ended() })
		if a.sess.State != session.Done || !a.answer.open || len(a.answer.turns) != 2 || a.answer.turns[1].Answer.Content != "two" {
			t.Fatalf("follow-up state=%s turns=%+v", a.sess.State, a.answer.turns)
		}
	})

	t.Run("rewrite with strict shortcuts stops on transcribe shortcut", func(t *testing.T) {
		chat := &fakeChat{text: "Polished."}
		set, keys, _ := fileSetup(t, "polish this", chat)
		a := newSessionApp(t, helpertest.Opt("selection", "rough draft"), func(s *settings.Settings) {
			set(s)
			s.Features.StrictShortcuts = true
			s.Features.Transcribe.SelectionAction = settings.SelectionRewrite
		}, keys)
		front := helpertest.Apps["com.tinyspeck.slackmacgap"]
		press := func(binding string) {
			a.hotkeyFired(proto.HotkeyEventParams{Binding: binding, Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Front: &front})
		}
		press("transcribe/0")
		a.pump("rewrite recording", func() bool {
			return a.sess.State == session.Recording && a.sess.Kind == store.KindRewrite && len(a.sess.Levels) >= 5
		})
		// Another feature's shortcut must not stop it under Strict shortcuts.
		press("translate/0")
		pressed := time.Now()
		a.pump("still recording", func() bool { return time.Since(pressed) > 250*time.Millisecond || a.sess.State != session.Recording })
		if a.sess.State != session.Recording {
			t.Fatalf("Translate shortcut stopped Rewrite under Strict shortcuts: %s", a.sess.State)
		}
		// The Transcribe shortcut that started it must stop and send it.
		press("transcribe/0")
		a.pump("rewrite done", func() bool { return a.sess.State.Ended() })
		if a.sess.State != session.Done || a.sess.Kind != store.KindRewrite {
			t.Fatalf("end state=%s kind=%s", a.sess.State, a.sess.Kind)
		}
	})

	t.Run("rewrite with strict shortcuts and long press stops on release", func(t *testing.T) {
		chat := &fakeChat{text: "Held rewrite."}
		set, keys, _ := fileSetup(t, "rewrite held", chat)
		a := newSessionApp(t, helpertest.Opt("selection", "hold me"), func(s *settings.Settings) {
			set(s)
			s.Features.StrictShortcuts = true
			s.Features.Transcribe.SelectionAction = settings.SelectionRewrite
			s.Features.Transcribe.Hotkeys = []settings.Hotkey{{Keys: "RightOption", Trigger: settings.TriggerLong}}
		}, keys)
		front := helpertest.Apps["com.tinyspeck.slackmacgap"]
		a.hotkeyFired(proto.HotkeyEventParams{Binding: "transcribe/0", Phase: proto.PhaseDown, Behavior: proto.BehaviorLongPress, Front: &front})
		a.pump("rewrite recording", func() bool {
			return a.sess.State == session.Recording && a.sess.Kind == store.KindRewrite && len(a.sess.Levels) >= 5
		})
		a.hotkeyFired(proto.HotkeyEventParams{Binding: "transcribe/0", Phase: proto.PhaseUp, Behavior: proto.BehaviorLongPress, Front: &front})
		a.pump("rewrite done", func() bool { return a.sess.State.Ended() })
		if a.sess.State != session.Done || a.sess.Kind != store.KindRewrite || a.sess.Result != "Held rewrite." {
			t.Fatalf("end state=%s kind=%s result=%q", a.sess.State, a.sess.Kind, a.sess.Result)
		}
	})

	startHold := func(t *testing.T, a *sessionApp) proto.HotkeyEventParams {
		t.Helper()
		front := helpertest.Apps["com.tinyspeck.slackmacgap"]
		a.syncHotkeys()
		a.hotkeyGen = max(a.hotkeyGen, 2) // Generation zero bypasses the stale-event guard.
		e := proto.HotkeyEventParams{Binding: "transcribe/0", Phase: proto.PhaseDown, Behavior: proto.BehaviorLongPress, Front: &front, Generation: a.hotkeyGen}
		a.hotkeyFired(e)
		if a.selPress == nil || a.holdGen != e.Generation || a.hotkeyGen <= e.Generation {
			t.Fatalf("probe did not reconfigure shortcuts: %d -> %d", e.Generation, a.hotkeyGen)
		}
		e.Phase = proto.PhaseUp
		return e
	}

	t.Run("rewrite race: hold released before first recording snapshot", func(t *testing.T) {
		set, keys, _ := fileSetup(t, "rewrite held", &fakeChat{text: "Held rewrite."})
		a := newSessionApp(t, helpertest.Opt("selection", "hold me"), func(s *settings.Settings) {
			set(s)
			s.Features.StrictShortcuts = true
			s.Features.Transcribe.SelectionAction = settings.SelectionRewrite
			s.Features.Transcribe.Hotkeys = []settings.Hotkey{{Keys: "RightOption", Trigger: settings.TriggerLong}}
		}, keys)
		release := startHold(t, a)
		a.pump("probe finished", func() bool { return a.selPress == nil })
		cur := a.currentSession()
		if a.box.session == "" || cur.ID != a.box.session || cur.Kind != store.KindRewrite ||
			cur.State != session.Recording || a.sess.State != session.Idle {
			t.Fatalf("expected unpublished Rewrite, box=%q manager=%s UI=%s", a.box.session, cur.State, a.sess.State)
		}
		stale := release
		stale.Generation--
		a.hotkeyFired(stale)
		// boxSend approves the send synchronously; Stop changes state later.
		a.boxShare.mu.Lock()
		approved := a.boxShare.reviewApproved
		a.boxShare.mu.Unlock()
		if approved || a.currentSession().State != session.Recording {
			t.Fatal("an earlier hold's release stopped the new recording")
		}
		a.hotkeyFired(release)
		a.pump("released Rewrite ended", func() bool { return a.sess.State.Ended() })
		// An immediate release may leave too little audio to send.
		if a.sess.ID != cur.ID || a.sess.State == session.Failed || a.holdGen != 0 {
			t.Fatalf("after release: session=%q state=%s problem=%v hold=%d", a.sess.ID, a.sess.State, a.sess.Problem, a.holdGen)
		}
	})

	t.Run("rewrite falls back to transcribe", func(t *testing.T) {
		for _, tc := range []struct {
			name   string
			opts   string
			front  proto.App
			hidden []string
		}{
			{"no selection", "", helpertest.Apps["com.tinyspeck.slackmacgap"], nil},
			{"missing target pid", helpertest.Opt("selection", "Ghostty"), proto.App{BundleID: "com.tinyspeck.slackmacgap", Name: "Slack"}, nil},
			{"copy-only selection", helpertest.Opt("copy-selection", "Ghostty"), helpertest.Apps["com.tinyspeck.slackmacgap"], nil},
			{"whitespace and object replacement", helpertest.Opt("selection", "  \uFFFC \n"), helpertest.Apps["com.tinyspeck.slackmacgap"], nil},
			{"probe timeout", helpertest.Opt("selection", "Ghostty") + "," + helpertest.Opt("delay", "textio.selection:500"), helpertest.Apps["com.tinyspeck.slackmacgap"], nil},
			{"skipped app obsidian", helpertest.Opt("selection", "Ghostty"), proto.App{PID: 4242, BundleID: "md.obsidian", Name: "Obsidian"}, nil},
			{"rewrite hidden", helpertest.Opt("selection", "Ghostty"), helpertest.Apps["com.tinyspeck.slackmacgap"], []string{settings.HideRewrite}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				set, keys, _ := fileSetup(t, "hello", &fakeChat{text: "Hello."})
				log := filepath.Join(t.TempDir(), "selection.jsonl")
				opts := strings.TrimPrefix(tc.opts+","+helpertest.Opt("selection-log", log), ",")
				a := newSessionApp(t, opts, func(s *settings.Settings) {
					set(s)
					s.Features.Transcribe.SelectionAction = settings.SelectionRewrite
					s.Features.Hidden = tc.hidden
				}, keys)
				front := tc.front
				a.hotkeyFired(proto.HotkeyEventParams{Binding: "transcribe/0", Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Front: &front})
				a.pump("transcribe recording", func() bool { return a.sess.State == session.Recording })
				if a.sess.Kind != store.KindTranscribe || a.box.open {
					t.Fatalf("kind=%s box.open=%v, want Transcribe without box", a.sess.Kind, a.box.open)
				}
				if front.PID == 0 {
					if b, err := os.ReadFile(log); len(b) != 0 || err != nil && !os.IsNotExist(err) {
						t.Fatalf("selection log without target PID: %q, %v", b, err)
					}
				}
			})
		}
	})

	t.Run("rewrite race: long-press released during probe does not start", func(t *testing.T) {
		set, keys, _ := fileSetup(t, "hello", &fakeChat{text: "Hello."})
		a := newSessionApp(t, helpertest.Opt("selection", "Ghostty"), func(s *settings.Settings) {
			set(s)
			s.Features.Transcribe.SelectionAction = settings.SelectionRewrite
			s.Features.Transcribe.Hotkeys = []settings.Hotkey{{Keys: "RightOption", Trigger: settings.TriggerLong}}
		}, keys)
		release := startHold(t, a)
		stale := release
		stale.Generation--
		a.hotkeyFired(stale)
		if a.selPress.released {
			t.Fatal("an earlier hold's release ended the new hold during the probe")
		}
		a.hotkeyFired(release)
		if !a.selPress.released {
			t.Fatal("the current hold's release was dropped")
		}
		a.pump("probe finished", func() bool { return a.selPress == nil })
		if a.sess.ID != "" || a.sess.State != session.Idle || a.box.open {
			t.Fatalf("started after long-press release: sess=%+v box.open=%v", a.sess, a.box.open)
		}
	})

	for _, tc := range []struct{ name, action string }{
		{"rewrite race: cancel during probe does not start", settings.SelectionRewrite},
		{"dictionary race: cancel during probe does not add term", settings.SelectionDictionary},
	} {
		t.Run(tc.name, func(t *testing.T) {
			set, keys, _ := fileSetup(t, "hello", &fakeChat{text: "Hello."})
			a := newSessionApp(t, helpertest.Opt("selection", "Ghostty"), func(s *settings.Settings) {
				set(s)
				s.Features.Transcribe.SelectionAction = tc.action
			}, keys)
			a.syncHotkeys()
			checkSelectionHotkeys(t, a, false)
			tap(a, "transcribe/0", textEditApp)
			if a.selPress == nil {
				t.Fatal("selection probe did not start")
			}
			checkSelectionHotkeys(t, a, true)
			a.hotkeyFired(proto.HotkeyEventParams{Binding: proto.HotkeyCancel, Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Generation: a.hotkeyGen})
			a.pump("probe finished", func() bool { return a.selPress == nil })
			checkSelectionHotkeys(t, a, false)
			if a.sess.ID != "" || a.sess.State != session.Idle || a.box.open || a.notice != nil {
				t.Fatalf("acted after cancel: sess=%+v box.open=%v notice=%+v", a.sess, a.box.open, a.notice)
			}
			if terms, err := a.lib.store.Dictionary().List(context.Background(), ""); err != nil || len(terms) != 0 {
				t.Errorf("term added after cancel: %+v (%v)", terms, err)
			}
		})
	}
}

package main

import (
	"fmt"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestDictateOverASelectionReplaces: words dictated while text is
// selected in Slack's field wait in the card, whose button says Replace;
// pressing it pastes them into Slack, over the selection.
func TestDictateOverASelectionReplaces(t *testing.T) {
	ev := script(t,
		hotkeyLine(0, "transcribe/0", proto.PhaseTrigger),
		hotkeyLine(250, "transcribe/0", proto.PhaseTrigger),
	)
	a := newSessionApp(t, helpertest.Opt("selection", "Good morning.")+","+ev, func(s *settings.Settings) {
		// The dictionary on: a few words selected no longer go to it.
		s.Features.Transcribe.Enhance, s.Dictionary.Enabled = false, true
	}, &fakeLocal{ASRP: fakeStreamer{final: "你好"}})
	a.pump("the end", func() bool { return a.sess.State.Ended() })
	end := a.sess
	if end.State != session.Done || end.Inserted || !end.Card || end.Delivery != deliver.ReasonReplace || !a.answer.open || len(a.pasted()) != 0 {
		t.Fatalf("end %+v, card %v, pasted %+v", end, a.answer.open, a.pasted())
	}
	card := a.cachedCard()
	if len(card.Inputs) != 1 || !strings.Contains(fmt.Sprint(card.Inputs[0]), "Good morning.") {
		t.Errorf("the card quotes %+v, want the selection", card.Inputs)
	}
	if !card.Replace || card.InsertTooltip != i18n.T("Replace the selection in %s (R)", "Slack") {
		t.Errorf("the card's button: replace %v, tip %q", card.Replace, card.InsertTooltip)
	}
	a.insertAnswer()
	a.pump("the replace", func() bool { return !a.answer.open })
	if p := a.pasted(); len(p) != 1 || p[0].TargetPID != end.Target.PID || p[0].Text != "你好" {
		t.Fatalf("pasted %+v", p)
	}
}

// TestReplaceAfterTheSelectionChanged: the user went to TextEdit before
// pressing Replace: the selection is not there any more, so nothing is
// typed; the card copies the text and says so.
func TestReplaceAfterTheSelectionChanged(t *testing.T) {
	ev := script(t,
		hotkeyLine(0, "transcribe/0", proto.PhaseTrigger),
		hotkeyLine(250, "transcribe/0", proto.PhaseTrigger),
		activatedLine(1500, "com.apple.TextEdit"), // after the end
	)
	a := newSessionApp(t, helpertest.Opt("selection", "Good morning.")+","+ev, func(s *settings.Settings) {
		s.Features.Transcribe.Enhance = false
	}, &fakeLocal{ASRP: fakeStreamer{final: "你好"}})
	var copied []string
	a.copyText = func(s string) error { copied = append(copied, s); return nil }
	a.pump("the end", func() bool { return a.sess.State.Ended() })
	if !a.answer.open || !a.answer.replace {
		t.Fatalf("end %+v, card %+v", a.sess, a.answer)
	}
	a.pump("TextEdit in front", func() bool { return a.front.PID == 530 })
	a.insertAnswer()
	a.pump("the copy", func() bool { return len(copied) == 1 })
	if len(a.pasted()) != 0 || copied[0] != "你好" || !a.answer.open || a.answer.msg != i18n.T("The selection has changed. Copied.") {
		t.Errorf("pasted %+v, copied %q, card open %v, says %q", a.pasted(), copied, a.answer.open, a.answer.msg)
	}
}

// TestNoPillBesideItsOwnCard: a dictation whose result goes to the card
// (over a selection) is still live while its clean-up streams into it;
// the pill's own window stays hidden then. It flashed beside the card.
func TestNoPillBesideItsOwnCard(t *testing.T) {
	a, _, _ := newTestApp(t)
	snap(a, session.Snapshot{ID: "d1", Kind: store.KindTranscribe, State: session.Recording})
	snap(a, session.Snapshot{ID: "d1", Kind: store.KindTranscribe, State: session.Composing})
	snap(a, session.Snapshot{ID: "d1", Kind: store.KindTranscribe, State: session.Composing, Draft: "你好", Card: true, Replace: true, Result: "你好", Delivery: deliver.ReasonReplace})
	if main := a.overlayModeNow(); a.pillModeNow(main) != ovHidden {
		t.Fatalf("main %s, the pill window shows %s", main, a.pillModeNow(main))
	}
}

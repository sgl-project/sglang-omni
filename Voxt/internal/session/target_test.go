package session

import (
	"context"
	"sync/atomic"
	"testing"
	"testing/synctest"

	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestDictateOverASelection: text selected in an editable field as a
// dictation starts is not overwritten unasked: the words wait in the card,
// whose Insert replaces the selection (Snapshot.Replace). A caret, or a
// selection on a page that takes no text, changes nothing: the words go
// in as before.
func TestDictateOverASelection(t *testing.T) {
	for _, tc := range []struct {
		name    string
		focus   proto.FocusResult
		replace bool
	}{
		{"a selection in a text field", proto.FocusResult{PID: slack.PID, Role: "AXTextArea", Editable: true, Selection: &proto.TextRange{Location: 2, Length: 5}}, true},
		{"a caret", proto.FocusResult{PID: slack.PID, Role: "AXTextArea", Editable: true, Selection: &proto.TextRange{Location: 2}}, false},
		{"a selection on a page, unread", proto.FocusResult{PID: slack.PID, Role: "AXWebArea", Selection: &proto.TextRange{Location: 2, Length: 5}}, false},
		{"a password field", proto.FocusResult{PID: slack.PID, Role: "AXTextField", Subrole: "AXSecureTextField", Editable: true, Selection: &proto.TextRange{Length: 5}}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := newHarness(t, &fakeFile{text: "hello"}, &fakeLLM{text: "Hello."}, func(_ *Config, s *settings.Settings) { s.Features.Transcribe.Enhance = false })
			h.text.focus = tc.focus
			id, err := h.m.Start(StartRequest{Kind: store.KindTranscribe, Target: slack})
			if err != nil {
				t.Fatal(err)
			}
			h.speak(id, 3)
			end := h.rec.wait(t)
			pasted := h.text.pastes()
			if tc.replace {
				if len(pasted) != 0 || end.Inserted || !end.Card || end.Delivery != deliver.ReasonReplace || !end.Replace || end.Result == "" ||
					end.OverAt == nil || *end.OverAt != *tc.focus.Selection {
					t.Errorf("want the card's Replace: pasted %q, end %+v", pasted, end)
				}
				return
			}
			if end.Replace || end.Delivery == deliver.ReasonReplace {
				t.Errorf("not a replace: end %+v", end)
			}
			if tc.focus.Subrole == "" && (len(pasted) != 1 || !end.Inserted) {
				t.Errorf("want it inserted: pasted %q, end %+v", pasted, end)
			}
		})
	}
}

// TestDictateOverASelectionCardOn: with the card switch on, the card still
// replaces the selection, and quotes it (read without ⌘C).
func TestDictateOverASelectionCardOn(t *testing.T) {
	sel := &fakeSelector{text: "Good", copyText: "copied"}
	h := newHarness(t, &fakeFile{text: "hello"}, &fakeLLM{text: "Hello."}, func(c *Config, s *settings.Settings) {
		c.Select = sel
		s.Features.Transcribe.Enhance, s.Features.Transcribe.ShowCard = false, true
	})
	h.text.focus = proto.FocusResult{PID: slack.PID, Role: "AXTextArea", Editable: true, Selection: &proto.TextRange{Length: 5}}
	id, err := h.m.Start(StartRequest{Kind: store.KindTranscribe, Target: slack})
	if err != nil {
		t.Fatal(err)
	}
	// The pill quotes it while it records.
	h.rec.waitFor(t, "the selection while recording", func(s Snapshot) bool { return s.State == Recording && s.Selected && s.Over == "Good" })
	h.speak(id, 3)
	if end := h.rec.wait(t); !end.Card || end.Delivery != deliver.ReasonCard || !end.Replace || end.Over != "Good" || len(h.text.pastes()) != 0 {
		t.Errorf("end %+v", end)
	}
	if p := sel.params(); len(p) != 1 || p[0].AllowCopy {
		t.Errorf("selection reads %+v", p)
	}
}

// TestDictateOverAReadOnlySelection: text selected on a page, where none
// can be typed, as a dictation starts: the words wait in the card, which
// quotes the selection and whose main action is Copy.
func TestDictateOverAReadOnlySelection(t *testing.T) {
	h := newHarness(t, &fakeFile{text: "hello"}, &fakeLLM{text: "Hello."}, func(c *Config, s *settings.Settings) {
		c.Select = &fakeSelector{text: "the release notes"}
		s.Features.Transcribe.Enhance = false
	})
	h.text.focus = proto.FocusResult{PID: slack.PID, Role: "AXWebArea"}
	id, err := h.m.Start(StartRequest{Kind: store.KindTranscribe, Target: slack})
	if err != nil {
		t.Fatal(err)
	}
	h.speak(id, 3)
	end := h.rec.wait(t)
	if len(h.text.pastes()) != 0 || end.Inserted || !end.Card || end.Delivery != deliver.ReasonNotEditable || end.Replace || !end.ReadOnly || end.Over != "the release notes" {
		t.Errorf("end %+v", end)
	}
}

// TestTranslateAReadOnlySelection: a selection on a page is translated
// into the card, whose main action is Copy, with the card switch on or off.
func TestTranslateAReadOnlySelection(t *testing.T) {
	for _, card := range []bool{false, true} {
		h := newHarness(t, &fakeFile{}, &fakeLLM{text: "早上好"}, func(c *Config, s *settings.Settings) {
			c.Select = &fakeSelector{text: "Good morning"}
			s.Features.Translate.ShowCard = card
		})
		h.text.focus = proto.FocusResult{PID: slack.PID, Role: "AXWebArea"}
		if _, err := h.m.Start(StartRequest{Kind: store.KindTranslate, Target: slack}); err != nil {
			t.Fatal(err)
		}
		end := h.rec.wait(t)
		if len(h.text.pastes()) != 0 || !end.Card || end.Replace || !end.ReadOnly || end.Result != "早上好" {
			t.Errorf("card %v: end %+v", card, end)
		}
	}
}

// A transient failure in either focus read used to turn a bound rewrite
// into an unrestricted Insert action on the answer card.
func TestReplacementRetryKeepsOriginalField(t *testing.T) {
	for _, failAt := range []int32{2, 3} {
		h := newHarness(t, &fakeFile{text: "rewrite it"}, &fakeLLM{text: "Team, please ship on Friday."}, func(c *Config, s *settings.Settings) {
			c.Select = &fakeSelector{text: "ship"}
			rewriteNoCard(s)
		})
		original := proto.TextRange{Location: 2, Length: 4, Field: "first"}
		h.text.focus.Selection = &original
		var reads atomic.Int32
		h.text.onFocus = func(ctx context.Context) error {
			if reads.Add(1) == failAt {
				return context.DeadlineExceeded
			}
			return nil
		}
		id, err := h.m.Start(StartRequest{Kind: store.KindRewrite, Target: slack})
		if err != nil {
			t.Fatal(err)
		}
		h.speak(id, 4)
		end := h.rec.wait(t)
		if !end.Card || !end.Replace || end.OverAt == nil || *end.OverAt != original || end.Over != "ship" || len(h.text.pastes()) != 0 {
			t.Fatalf("read %d lost the replacement: %+v", failAt, end)
		}
		other := original
		other.Field = "second"
		h.text.focus.Selection = &other
		retry := deliver.Request{Target: slack, Text: end.Result, Replace: end.Replace, Over: end.OverAt, AnyEditable: true}
		if got := deliver.Insert(t.Context(), h.text, retry); got.Reason != deliver.ReasonSelectionChanged || len(h.text.pastes()) != 0 {
			t.Fatalf("read %d reached another field: %+v", failAt, got)
		}
		h.text.focus.Selection = &original
		if got := deliver.Insert(t.Context(), h.text, retry); !got.Inserted || len(h.text.pastes()) != 1 {
			t.Fatalf("read %d could not retry the original field: %+v", failAt, got)
		}
	}
}

// A translation can read selected text before the initial focus reply.
// Hold every focus read until the selection has already been processed.
func TestTranslationRetainsALateFocusReply(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		h := newHarness(t, &fakeFile{}, &fakeLLM{text: "早上好"}, func(c *Config, s *settings.Settings) {
			c.Select = &fakeSelector{text: "Good morning"}
			s.Features.Translate.Target = "zh-Hans"
		})
		original := proto.TextRange{Length: 12, Field: "first"}
		h.text.focus.Selection = &original
		release := make(chan struct{})
		h.text.onFocus = func(ctx context.Context) error {
			select {
			case <-release:
				return nil
			case <-ctx.Done():
				return ctx.Err()
			}
		}
		if _, err := h.m.Start(StartRequest{Kind: store.KindTranslate, Target: slack}); err != nil {
			t.Fatal(err)
		}
		synctest.Wait()
		close(release)
		end := h.rec.wait(t)
		if end.State != Done || !end.Replace || end.OverAt == nil || *end.OverAt != original {
			t.Fatal("translation lost the original selection")
		}
	})
}

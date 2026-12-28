package session

import (
	"testing"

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

// A terminal can show a caret to Accessibility while its output is selected.
// Translate must ask for the right fallback before starting the microphone.
func TestTranslateTerminalSelection(t *testing.T) {
	for _, tc := range []struct {
		name, bundle, terminal, copied string
		withoutCopy, speak             bool
	}{
		{"iTerm2", "com.googlecode.iterm2", "app", "build failed", false, false},
		{"Terminal", "com.apple.Terminal", "app", "first line\nsecond line", false, false},
		{"Ghostty", "com.mitchellh.ghostty", "app", "first line\n", false, false},
		{"kitty", "net.kovidgoyal.kitty", "app", "build failed", false, false},
		{"WezTerm", "com.github.wez.wezterm", "app", "build failed", false, false},
		{"Alacritty", "org.alacritty", "app", "build failed", false, false},
		{"Warp", "dev.warp.Warp-Stable", "app", "build failed", false, false},
		{"unknown host", "example.unlisted", "xterm", "build failed", false, false},
		{"no bundle ID", "", "xterm", "build failed", false, false},
		{"Orca", "com.stablyai.orca", "xterm", "build failed", false, false},
		{"VS Code terminal", vscode.BundleID, "xterm", "build failed", false, false},
		{"VS Code editor", vscode.BundleID, "", "an unselected line", false, true},
		{"no selection", "com.mitchellh.ghostty", "app", "", false, true},
		{"copy forbidden", "com.apple.Terminal", "app", "unrelated text", true, true},
		{"xterm copy forbidden", vscode.BundleID, "xterm", "unrelated text", true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sel := &fakeSelector{terminal: tc.terminal, copyText: tc.copied}
			h := newHarness(t, &fakeFile{text: "hello"}, &fakeLLM{text: "翻译结果"}, func(c *Config, _ *settings.Settings) { c.Select = sel })
			if !tc.speak {
				h.asr = nil // translating a selection must work without a speech model
				h.text.focus.Selection = &proto.TextRange{Location: 959}
			}
			target := proto.App{PID: 812, BundleID: tc.bundle}
			id, err := h.m.Start(StartRequest{Kind: store.KindTranslate, Target: target, SelectionWithoutCopy: tc.withoutCopy})
			if err != nil {
				t.Fatal(err)
			}
			if tc.speak {
				h.speak(id, 5)
			}
			end := h.rec.wait(t)
			if end.State != Done || tc.speak != (h.audio.recorded() > 0) {
				t.Fatalf("state %s, recorded %d frames", end.State, h.audio.recorded())
			}
			if tc.speak && end.Selection != "" || !tc.speak && (end.SelectionVia != proto.ViaCopy || end.Selection != tc.copied) {
				t.Errorf("selection %q via %q", end.Selection, end.SelectionVia)
			}
			// The terminal's focused AXTextArea accepts a paste even though the
			// user selected output. Never write the translation to the prompt.
			if !tc.speak && (end.Inserted || !end.Card || len(h.text.pastes()) != 0) {
				t.Errorf("card %v, inserted %v, pastes %q", end.Card, end.Inserted, h.text.pastes())
			}
			if !tc.speak && (end.Replace || !end.ReadOnly || end.OverAt != nil) {
				t.Errorf("replace %v, readOnly %v, overAt %v", end.Replace, end.ReadOnly, end.OverAt)
			}
			if p := sel.params(); len(p) != 1 || p[0].PID != target.PID ||
				(tc.withoutCopy && p[0].TerminalCopy != "") || (tc.bundle == vscode.BundleID && p[0].AllowCopy) {
				t.Errorf("selection params %+v", p)
			}
		})
	}
}

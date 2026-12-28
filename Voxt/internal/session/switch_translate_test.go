package session

import (
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestSwitchToTranslateWithASelection: a dictation switched to Translate
// while text is selected translates the selection when nothing is said
// (as Translate's shortcut), and the words said when something is; either
// waits in the card, with Replace for editable selections. With nothing
// selected and nothing said, nothing happens.
func TestSwitchToTranslateWithASelection(t *testing.T) {
	inField := proto.FocusResult{PID: slack.PID, Role: "AXTextArea", Editable: true, Selection: &proto.TextRange{Length: 12}}
	for _, tc := range []struct {
		name     string
		said     string
		sel      string
		source   string // what the model translates; "": not asked
		problem  string
		selected string // Snapshot.Selection: the source when it is the selection
		terminal bool   // only Copy sees the selected terminal output
	}{
		{name: "nothing said: the selection", said: "  ", sel: "Good morning", source: "Good morning", selected: "Good morning"},
		{name: "nothing said: terminal output", said: "  ", sel: "build failed", source: "build failed", selected: "build failed", terminal: true},
		{name: "words said: terminal output", said: "see you at five", sel: "build failed", source: "see you at five", terminal: true},
		{name: "words said: the words", said: "see you at five", sel: "Good morning", source: "see you at five"},
		{name: "nothing said, nothing selected", said: "  ", problem: ProblemNoWords},
	} {
		t.Run(tc.name, func(t *testing.T) {
			model := &fakeLLM{text: "早上好"}
			target, sel := slack, &fakeSelector{text: tc.sel}
			if tc.terminal {
				target.BundleID = "com.googlecode.iterm2"
				sel = &fakeSelector{terminal: "app", copyText: tc.sel}
			}
			h := newHarness(t, &fakeFile{text: tc.said}, model, func(c *Config, s *settings.Settings) {
				c.Select = sel
				s.Features.Transcribe.Enhance, s.Features.Translate.ShowCard = false, false
			})
			h.text.focus = inField
			if tc.terminal {
				h.text.focus.Selection = &proto.TextRange{Location: 959}
			} else if tc.sel == "" {
				h.text.focus.Selection = nil
			}
			id, err := h.m.Start(StartRequest{Kind: store.KindTranscribe, Target: target})
			if err != nil {
				t.Fatal(err)
			}
			h.waitRecorded(2)
			if !h.m.Switch(id, store.KindTranslate) {
				t.Fatal("Switch refused")
			}
			h.speak(id, 5)
			end := h.rec.wait(t)
			reqs := model.requests()
			if tc.source == "" {
				if end.Problem == nil || end.Problem.Code != tc.problem || len(reqs) != 0 || end.Card || len(h.text.pastes()) != 0 {
					t.Fatalf("end %+v, %d requests", end, len(reqs))
				}
				return
			}
			if len(reqs) != 1 {
				t.Fatalf("%d requests, problem %+v, selection params %+v", len(reqs), end.Problem, sel.params())
			}
			if user := reqs[0].Messages[len(reqs[0].Messages)-1].Content; !strings.Contains(user, tc.source) || tc.source != tc.sel && strings.Contains(user, tc.sel) {
				t.Errorf("translated %q, want %q", user, tc.source)
			}
			if end.State != Done || end.Kind != store.KindTranslate || end.Result != "早上好" || end.Inserted || len(h.text.pastes()) != 0 ||
				!end.Card || end.Selection != tc.selected {
				t.Errorf("end %+v", end)
			}
			if tc.terminal && (end.Replace || !end.ReadOnly || end.OverAt != nil) {
				t.Errorf("replace %v, readOnly %v, overAt %v", end.Replace, end.ReadOnly, end.OverAt)
			}
			if !tc.terminal && (end.Delivery != deliver.ReasonReplace || !end.Replace || end.Over != tc.sel) {
				t.Errorf("replace %+v", end)
			}
		})
	}
}

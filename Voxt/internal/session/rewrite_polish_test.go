package session

import (
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestRewritePolishesTheInstruction: with Rewrite's polish switch on, the
// spoken instruction goes through Transcribe's clean-up first and the
// rewrite follows the cleaned one (wall 148: "GLM" heard as "gom"); off,
// one request follows the instruction as heard. The polished instruction
// never shows on the card as the answer.
func TestRewritePolishesTheInstruction(t *testing.T) {
	for _, on := range []bool{true, false} {
		model := &fakeLLM{texts: []string{"Write a note about GLM.", `{"title":"GLM","content":"A note."}`}}
		if !on {
			model.texts = model.texts[1:]
		}
		h := newHarness(t, &fakeFile{text: " write a note about gom "}, model, func(c *Config, s *settings.Settings) {
			c.Select = &fakeSelector{}
			s.Features.Rewrite.PolishInstruction = on
		})
		id, err := h.m.Start(StartRequest{Kind: store.KindRewrite, Target: slack})
		if err != nil {
			t.Fatal(err)
		}
		h.speak(id, 5)
		if end := h.rec.wait(t); end.State != Done {
			t.Fatalf("polish %t: end %s (problem %+v)", on, end.State, end.Problem)
		}
		for _, s := range h.rec.all() {
			if strings.Contains(s.Draft, "note about") {
				t.Fatalf("polish %t: the card showed the instruction as the answer: %q", on, s.Draft)
			}
		}
		reqs := model.requests()
		want := map[bool]int{true: 2, false: 1}[on]
		if len(reqs) != want {
			t.Fatalf("polish %t: %d requests, want %d", on, len(reqs), want)
		}
		last := reqs[len(reqs)-1].Messages
		user := last[len(last)-1].Content
		if on != strings.Contains(user, "about GLM") || on == strings.Contains(user, "about gom") {
			t.Errorf("polish %t: the rewrite was asked %q", on, user)
		}
	}
}

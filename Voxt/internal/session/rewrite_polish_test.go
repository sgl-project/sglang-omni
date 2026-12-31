package session

import (
	"context"
	"errors"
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

// TestRewritePolishSendsNoRemovedPicture: the user removed the clipboard
// picture from the box's preview; the polish request, sent before the
// box's choices apply, carries no picture either (review of #4819).
func TestRewritePolishSendsNoRemovedPicture(t *testing.T) {
	model := &fakeLLM{texts: []string{"Write a note about GLM.", `{"title":"GLM","content":"A note."}`}}
	h := newHarness(t, &fakeFile{text: "write a note about gom"}, model, func(c *Config, s *settings.Settings) {
		c.Select = &fakeSelector{} // the clipboard is read only where a selection can be
		s.Features.Rewrite.PolishInstruction = true
		s.Privacy.SendClipboardImage = true
		c.ClipboardImage = func(context.Context) ([]byte, error) { return []byte{0xff, 0xd8, 'c', 0xff, 0xd9}, nil }
		c.BoxInput = func(context.Context) (string, [][]byte, error) { return "", nil, nil }
		c.BoxAutoSuppressed = func() (bool, bool) { return false, true }
	})
	id, err := h.m.Start(StartRequest{Kind: store.KindRewrite, Box: true, Target: slack})
	if err != nil {
		t.Fatal(err)
	}
	h.speak(id, 5)
	if end := h.rec.wait(t); end.State != Done {
		t.Fatalf("end %s (problem %+v)", end.State, end.Problem)
	}
	reqs := model.requests()
	if len(reqs) != 2 {
		t.Fatalf("%d requests, want the polish and the rewrite", len(reqs))
	}
	for i, req := range reqs {
		if len(req.Images) != 0 {
			t.Errorf("request %d sent the removed picture", i+1)
		}
	}
}

// TestRewritePolishOnRetries: a retry of a spoken instruction follows the
// polished one, as the first run did: History's retry polishes the newly
// heard instruction, and the card keeps the polished one for its own
// retries (review of #4819).
func TestRewritePolishOnRetries(t *testing.T) {
	t.Run("history", func(t *testing.T) {
		model := &fakeLLM{texts: []string{"Write a note about GLM.", `{"title":"GLM","content":"A note."}`}}
		h, e := retryHarness(t, &fakeFile{text: "write a note about gom"}, model, false)
		base := h.m.cfg.Settings
		h.m.cfg.Settings = func() settings.Settings {
			s := base()
			s.Features.Rewrite.PolishInstruction = true
			return s
		}
		e.Kind = store.KindRewrite
		if _, err := h.m.Retry(context.Background(), RetryRequest{Entry: e}); err != nil {
			t.Fatal(err)
		}
		reqs := model.requests()
		if len(reqs) != 2 {
			t.Fatalf("%d requests, want the polish and the rewrite", len(reqs))
		}
		last := reqs[1].Messages
		if user := last[len(last)-1].Content; !strings.Contains(user, "about GLM") {
			t.Errorf("the rewrite was asked %q", user)
		}
	})
	t.Run("card", func(t *testing.T) {
		model := &fakeLLM{texts: []string{"Write a note about GLM.", `{"title":"GLM","content":"A note."}`}}
		h := newHarness(t, &fakeFile{text: "write a note about gom"}, model, func(c *Config, s *settings.Settings) {
			c.Select = &fakeSelector{}
			s.Features.Rewrite.PolishInstruction = true
		})
		id, err := h.m.Start(StartRequest{Kind: store.KindRewrite, Target: slack})
		if err != nil {
			t.Fatal(err)
		}
		h.speak(id, 5)
		// The card's retry sends Snapshot.Raw again (session_answer.go).
		if end := h.rec.wait(t); end.State != Done || end.Raw != "Write a note about GLM." {
			t.Fatalf("end %s, card instruction %q", end.State, end.Raw)
		}
	})
}

// TestRewritePolishStates: the snapshot says while the instruction is
// polished, with the words as heard, and whether the polish failed, so
// the card can say both (wall 162).
func TestRewritePolishStates(t *testing.T) {
	for _, fail := range []bool{false, true} {
		model := &fakeLLM{texts: []string{"Write a note about GLM.", `{"title":"GLM","content":"A note."}`}}
		if fail {
			model.texts, model.err, model.failOn = model.texts[1:], errors.New("down"), 1
		}
		h := newHarness(t, &fakeFile{text: "write a note about gom"}, model, func(c *Config, s *settings.Settings) {
			c.Select = &fakeSelector{}
			s.Features.Rewrite.PolishInstruction = true
		})
		id, err := h.m.Start(StartRequest{Kind: store.KindRewrite, Target: slack})
		if err != nil {
			t.Fatal(err)
		}
		h.speak(id, 5)
		end := h.rec.wait(t)
		if end.State != Done || end.Polishing || end.PolishFailed != fail {
			t.Fatalf("fail %t: end %s, polishing %t, polish failed %t", fail, end.State, end.Polishing, end.PolishFailed)
		}
		polishing := false
		for _, s := range h.rec.all() {
			if s.Polishing {
				polishing = true
				if s.Raw != "write a note about gom" {
					t.Errorf("fail %t: while polishing the instruction is %q", fail, s.Raw)
				}
			}
		}
		if !polishing {
			t.Errorf("fail %t: no snapshot said the instruction was being polished", fail)
		}
	}
}

// TestRewritePolishFallsBack: with "Switch models when one fails" on and
// the first model down, the instruction's polish asks the next model, as
// the rewrite does, instead of failing at once and telling the user the
// instruction went as heard (the demo's Rewrite showed that note while
// the rewrite itself fell back and answered). The rewrite then asks the
// model that answered, not the failed one again.
func TestRewritePolishFallsBack(t *testing.T) {
	main := &fakeLLM{err: errors.New("503 overloaded")}
	fallback := &fakeLLM{texts: []string{"Write a note about GLM.", `{"title":"GLM","content":"A note."}`}}
	h := newHarness(t, &fakeFile{text: "write a note about gom"}, main, func(c *Config, s *settings.Settings) {
		c.Select = &fakeSelector{}
		s.Features.Rewrite.PolishInstruction = true
	})
	h.fallback = fallback
	id, err := h.m.Start(StartRequest{Kind: store.KindRewrite, Target: slack})
	if err != nil {
		t.Fatal(err)
	}
	h.speak(id, 5)
	end := h.rec.wait(t)
	if end.State != Done || end.PolishFailed || end.Raw != "Write a note about GLM." || end.LLM.ID != "ollama" {
		t.Fatalf("end %s, polish failed %t, instruction %q, model %q (problem %+v)", end.State, end.PolishFailed, end.Raw, end.LLM.ID, end.Problem)
	}
	if a, b := len(main.requests()), len(fallback.requests()); a != 1 || b != 2 {
		t.Errorf("requests: first model %d, fallback %d; want 1 (the polish) and 2 (polish and rewrite)", a, b)
	}
}

// TestEndOfSpeechSendsOnlyTheWords: speech that ends in the Rewrite card is
// cleaned up, and only its words go to the language model. The selection, the
// typed text and the pictures, the clipboard's too, wait for the user's Send.
func TestEndOfSpeechSendsOnlyTheWords(t *testing.T) {
	picture := []byte{0xff, 0xd8, 'p', 0xff, 0xd9}
	model := &fakeLLM{texts: []string{"Make it about GLM."}}
	h := newHarness(t, &fakeFile{text: "make it about gom"}, model, func(c *Config, s *settings.Settings) {
		c.Select = &fakeSelector{text: "the selected secret"}
		s.Features.Rewrite.PolishInstruction = true
		s.Privacy.SendClipboardImage, s.Privacy.SendWindow = true, true
		c.ClipboardImage = func(context.Context) ([]byte, error) { return picture, nil }
		c.BoxInput = func(context.Context) (string, [][]byte, error) { return "the typed secret", [][]byte{picture}, nil }
		c.BoxSent = func() bool { return false }
	})
	id, err := h.m.Start(StartRequest{Kind: store.KindRewrite, Box: true, Target: slack, Said: "an earlier paragraph"})
	if err != nil {
		t.Fatal(err)
	}
	h.speak(id, 5)
	end := h.rec.wait(t)
	if !end.Held || end.Raw != "an earlier paragraph\nMake it about GLM." || end.Selection != "the selected secret" {
		t.Fatalf("end %s, held %v, %q, selection %q", end.State, end.Held, end.Raw, end.Selection)
	}
	reqs := model.requests()
	if len(reqs) != 1 || len(reqs[0].Images) != 0 {
		t.Fatalf("%d requests, the first with %d pictures", len(reqs), len(reqs[0].Images))
	}
	all := ""
	for _, m := range reqs[0].Messages {
		all += m.Content + "\n"
	}
	if !strings.Contains(all, "make it about gom") || strings.Contains(all, "secret") || strings.Contains(all, "earlier paragraph") {
		t.Errorf("the clean-up was sent %q", all)
	}
}

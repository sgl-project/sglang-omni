package session

import (
	"bytes"
	"context"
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

func TestRewritePolishDoesNotSendRemovedImage(t *testing.T) {
	model := &fakeLLM{texts: []string{"Write a note about GLM.", "A note."}}
	h := newHarness(t, &fakeFile{text: "write a note about gom"}, model, func(c *Config, s *settings.Settings) {
		c.Select = &fakeSelector{}
		c.ClipboardImage = func(context.Context) ([]byte, error) { return []byte{0xff, 0xd8, 'c', 0xff, 0xd9}, nil }
		c.BoxAutoSuppressed = func() (bool, bool) { return false, true }
		s.Features.Rewrite.PolishInstruction = true
		s.Privacy.SendClipboardImage = true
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
		t.Fatalf("%d requests, want clean-up and rewrite", len(reqs))
	}
	for i, req := range reqs {
		if len(req.Images) != 0 {
			t.Errorf("request %d sent the removed image", i+1)
		}
	}
}

func TestRewritePolishKeepsOwnImageForAnswer(t *testing.T) {
	image := []byte{0xff, 0xd8, 'b', 0xff, 0xd9}
	model := &fakeLLM{texts: []string{"Write a note about GLM.", "A note."}}
	h := newHarness(t, &fakeFile{text: "write a note about gom"}, model, func(c *Config, s *settings.Settings) {
		c.Select = &fakeSelector{}
		s.Features.Rewrite.PolishInstruction = true
	})
	id, err := h.m.Start(StartRequest{Kind: store.KindRewrite, Box: true, Images: [][]byte{image}, Target: slack})
	if err != nil {
		t.Fatal(err)
	}
	h.speak(id, 5)
	if end := h.rec.wait(t); end.State != Done {
		t.Fatalf("end %s (problem %+v)", end.State, end.Problem)
	}
	reqs := model.requests()
	if len(reqs) != 2 || len(reqs[0].Images) != 0 || len(reqs[1].Images) != 1 || !bytes.Equal(reqs[1].Images[0], image) {
		t.Fatalf("polish or answer images are wrong: %+v", reqs)
	}
}

func TestRewritePolishKeepsWindowForAnswer(t *testing.T) {
	image := []byte{0xff, 0xd8, 'w', 0xff, 0xd9}
	model := &fakeLLM{texts: []string{"Write a note about GLM.", "A note."}}
	h := newHarness(t, &fakeFile{text: "write a note about gom"}, model, func(c *Config, s *settings.Settings) {
		c.Select = &fakeSelector{}
		c.Window = func(context.Context, int) ([]byte, error) { return image, nil }
		s.Features.Rewrite.PolishInstruction = true
		s.Privacy.SendWindow = true
	})
	id, err := h.m.Start(StartRequest{Kind: store.KindRewrite, Target: slack})
	if err != nil {
		t.Fatal(err)
	}
	h.speak(id, 5)
	if end := h.rec.wait(t); end.State != Done {
		t.Fatalf("end %s (problem %+v)", end.State, end.Problem)
	}
	reqs := model.requests()
	if len(reqs) != 2 || len(reqs[0].Images) != 0 || len(reqs[1].Images) != 1 || !bytes.Equal(reqs[1].Images[0], image) {
		t.Fatalf("polish or answer images are wrong: %+v", reqs)
	}
}

func TestRewriteTextRetryPolishesOnlySpokenInstruction(t *testing.T) {
	for _, spoken := range []bool{true, false} {
		model := &fakeLLM{texts: []string{"Write a note about GLM.", "A note."}}
		h := newHarness(t, &fakeFile{text: "unused"}, model, func(_ *Config, s *settings.Settings) {
			s.Features.Rewrite.PolishInstruction = true
		})
		_, err := h.m.Start(StartRequest{Kind: store.KindRewrite, Target: slack, Text: &TextInput{
			Raw: "write a note about gom", Selection: "A draft.", SpokenInstruction: spoken,
		}})
		if err != nil {
			t.Fatal(err)
		}
		if end := h.rec.wait(t); end.State != Done {
			t.Fatalf("spoken %t: end %s (problem %+v)", spoken, end.State, end.Problem)
		}
		reqs := model.requests()
		want := 1
		if spoken {
			want = 2
		}
		if len(reqs) != want {
			t.Fatalf("spoken %t: %d requests, want %d", spoken, len(reqs), want)
		}
		last := reqs[len(reqs)-1].Messages
		user := last[len(last)-1].Content
		if spoken != strings.Contains(user, "about GLM") || spoken == strings.Contains(user, "about gom") {
			t.Errorf("spoken %t: the retry was asked %q", spoken, user)
		}
	}
}

func TestRewriteBlankRecognitionKeepsTypedInstructionUnpolished(t *testing.T) {
	model := &fakeLLM{texts: []string{"A note.", "Another note.", "Write a note about GLM."}}
	h := newHarness(t, &fakeFile{text: " "}, model, func(c *Config, s *settings.Settings) {
		c.Select = &fakeSelector{}
		c.BoxInput = func(context.Context) (string, [][]byte, error) { return "write a note about gom", nil, nil }
		s.Features.Rewrite.PolishInstruction = true
	})
	id, err := h.m.Start(StartRequest{Kind: store.KindRewrite, Box: true, Target: slack})
	if err != nil {
		t.Fatal(err)
	}
	h.speak(id, 5)
	end := h.rec.wait(t)
	if end.State != Done || end.SpokenInstruction {
		t.Fatalf("typed fallback: end %s, spoken %t", end.State, end.SpokenInstruction)
	}
	if entries := h.hist.all(); len(entries) != 1 || entries[0].SpokenInstruction {
		t.Fatalf("typed fallback saved spoken provenance: %+v", entries)
	}
	_, err = h.m.Start(StartRequest{Kind: store.KindRewrite, Target: slack, Text: &TextInput{
		Raw: end.Raw, Selection: end.Selection, SpokenInstruction: end.SpokenInstruction,
	}})
	if err != nil {
		t.Fatal(err)
	}
	if retry := h.rec.wait(t); retry.State != Done {
		t.Fatalf("retry end %s (problem %+v)", retry.State, retry.Problem)
	}
	if reqs := model.requests(); len(reqs) != 2 {
		t.Fatalf("typed original and retry made %d requests, want 2", len(reqs))
	}
}

func TestRewriteRetryPolishesSpokenInstruction(t *testing.T) {
	model := &fakeLLM{texts: []string{"Write a note about GLM.", "A note."}}
	h, entry := retryHarness(t, &fakeFile{text: "write a note about gom"}, model, false)
	entry.Kind, entry.SourceText = store.KindRewrite, "A draft."
	currentSettings := h.m.cfg.Settings
	h.m.cfg.Settings = func() settings.Settings {
		s := currentSettings()
		s.Features.Rewrite.PolishInstruction = true
		return s
	}
	var drafts []string
	if _, err := h.m.Retry(context.Background(), RetryRequest{Entry: entry, OnDraft: func(draft string) {
		drafts = append(drafts, draft)
	}}); err != nil {
		t.Fatal(err)
	}
	for _, draft := range drafts {
		if strings.Contains(draft, "note about") {
			t.Errorf("the retry showed the instruction as its answer: %q", draft)
		}
	}
	if len(drafts) == 0 || drafts[len(drafts)-1] != "A note." {
		t.Errorf("the retry did not stream its answer: %q", drafts)
	}
	reqs := model.requests()
	if len(reqs) != 2 {
		t.Fatalf("%d requests, want clean-up and rewrite", len(reqs))
	}
	user := reqs[1].Messages[len(reqs[1].Messages)-1].Content
	if !strings.Contains(user, "about GLM") || strings.Contains(user, "about gom") {
		t.Errorf("the retry was asked %q", user)
	}
}

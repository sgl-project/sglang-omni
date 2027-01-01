package session

import (
	"context"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestBoxAutomaticInputsCanBeSuppressed(t *testing.T) {
	model := &fakeLLM{text: "We ship on Friday."}
	var clipReads, shots int
	h := newHarness(t, &fakeFile{text: "unused"}, model, func(c *Config, s *settings.Settings) {
		s.Privacy.SendClipboardImage, s.Privacy.SendWindow = true, true
		c.ClipboardImage = func(context.Context) ([]byte, error) { clipReads++; return []byte{0xff, 0xd8, 'c', 0xff, 0xd9}, nil }
		c.Window = func(context.Context, int) ([]byte, error) { shots++; return []byte{0xff, 0xd8, 'w', 0xff, 0xd9}, nil }
		c.BoxAutoSuppressed = func() (bool, bool) { return true, true }
	})
	if _, err := h.m.Start(StartRequest{Kind: store.KindRewrite, Box: true, Target: slack,
		Text: &TextInput{Raw: "make it polite", Selection: "ship friday?"}}); err != nil {
		t.Fatal(err)
	}
	end := h.rec.wait(t)
	if end.State != Done || end.Selection != "" || end.ImageHint != "" {
		t.Fatalf("suppressed input survived: end %s, selection %q, hint %q", end.State, end.Selection, end.ImageHint)
	}
	if clipReads != 0 || shots != 0 {
		t.Fatalf("automatic captures still ran: clipboard %d, window %d", clipReads, shots)
	}
	reqs := model.requests()
	if len(reqs) != 1 || len(reqs[0].Images) != 0 {
		t.Fatalf("images sent after suppression: %+v", reqs)
	}
}

// TestBoxClosedRetryKeepsTypedText: a retry from the answer card starts
// after its input box has closed, so an empty box read must not erase the
// typed text carried by the retry.
func TestBoxClosedRetryKeepsTypedText(t *testing.T) {
	model := &fakeLLM{text: "We ship on Friday."}
	h := newHarness(t, &fakeFile{text: "unused"}, model, func(c *Config, s *settings.Settings) {
		c.BoxInput = func(context.Context) (string, [][]byte, error) { return "", nil, nil }
	})
	if _, err := h.m.Start(StartRequest{Kind: store.KindRewrite, Box: true, Target: slack,
		Text: &TextInput{Raw: "make it polite", Selection: "ship friday?", Typed: "and cc the team"}}); err != nil {
		t.Fatal(err)
	}
	end := h.rec.wait(t)
	if end.State != Done || end.Typed != "and cc the team" {
		t.Fatalf("closed retry lost its typed text: end %s, typed %q", end.State, end.Typed)
	}
	reqs := model.requests()
	if len(reqs) != 1 {
		t.Fatalf("%d requests", len(reqs))
	}
	if user := reqs[0].Messages[len(reqs[0].Messages)-1].Content; !strings.Contains(user, "and cc the team") {
		t.Errorf("typed text missing from the user message:\n%s", user)
	}
}

func TestMissingLanguageModelDoesNotReviewAutomaticImage(t *testing.T) {
	review := make(chan struct{}, 1)
	h := newHarness(t, &fakeFile{text: "make it polite"}, nil, func(c *Config, s *settings.Settings) {
		s.Privacy.SendWindow = true
		c.Window = func(context.Context, int) ([]byte, error) { return []byte{0xff, 0xd8, 'w', 0xff, 0xd9}, nil }
		c.BoxReview = func(context.Context) error {
			review <- struct{}{}
			return nil
		}
	})
	if _, err := h.m.Start(StartRequest{Kind: store.KindRewrite, Box: true, Target: slack,
		Text: &TextInput{Raw: "make it polite", Selection: "ship friday?"}}); err != nil {
		t.Fatal(err)
	}
	end := h.rec.wait(t)
	if end.State != Failed || end.Problem == nil || end.Problem.Code != ProblemNoLLM {
		t.Fatalf("end %s, problem %+v", end.State, end.Problem)
	}
	select {
	case <-review:
		t.Fatal("the missing model error waited for an image review")
	default:
	}
}

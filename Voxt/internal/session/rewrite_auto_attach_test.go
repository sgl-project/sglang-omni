package session

import (
	"context"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// Rewrite takes pictures only from its composer's paste or drop path. The
// shortcut itself must not read the clipboard or capture the target window,
// even when the older automatic-image settings are still enabled.
func TestRewriteShortcutDoesNotAttachAutomaticImages(t *testing.T) {
	for _, tc := range []struct {
		name                    string
		box, typed, clip, image bool
	}{
		{name: "input card", box: true, clip: true},
		{name: "input card typed", box: true, typed: true, clip: true},
		{name: "direct rewrite", clip: true},
		{name: "window only"},
		{name: "selected image", box: true, image: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			model := &fakeLLM{text: "We ship on Friday."}
			var clipboardReads, windowReads int
			h := newHarness(t, &fakeFile{text: "make it polite"}, model, func(c *Config, s *settings.Settings) {
				selector := &fakeSelector{}
				if tc.image {
					selector.copyText = "[Image]"
					selector.copyImage = []byte{0xff, 0xd8, 'i', 0xff, 0xd9}
				}
				c.Select = selector
				s.Privacy.SendClipboardImage, s.Privacy.SendWindow = true, true
				c.ClipboardImage = func(context.Context) ([]byte, error) {
					clipboardReads++
					if tc.clip {
						return []byte{0xff, 0xd8, 'c', 0xff, 0xd9}, nil
					}
					return nil, nil
				}
				c.Window = func(context.Context, int) ([]byte, error) {
					windowReads++
					return []byte{0xff, 0xd8, 'w', 0xff, 0xd9}, nil
				}
			})
			req := StartRequest{Kind: store.KindRewrite, Box: tc.box, Target: slack}
			if tc.typed {
				req.Text = &TextInput{Raw: "make it polite"}
			}
			id, err := h.m.Start(req)
			if err != nil {
				t.Fatal(err)
			}
			if !tc.typed {
				h.speak(id, 3)
			}
			end := h.rec.wait(t)
			if end.State != Done || end.Result != "We ship on Friday." {
				t.Fatalf("end %s %q %+v", end.State, end.Result, end.Problem)
			}
			if clipboardReads != 0 || windowReads != 0 {
				t.Fatalf("automatic captures: clipboard %d, window %d", clipboardReads, windowReads)
			}
			if end.ImageHint != "" || len(end.ImagePreview) != 0 {
				t.Fatalf("automatic preview: %q (%d bytes)", end.ImageHint, len(end.ImagePreview))
			}
			reqs := model.requests()
			if len(reqs) != 1 || len(reqs[0].Images) != 0 {
				t.Fatalf("automatic images sent: %+v", reqs)
			}
		})
	}
}

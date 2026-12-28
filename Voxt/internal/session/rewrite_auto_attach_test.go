package session

import (
	"context"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// No feature shortcut may read the clipboard or capture a window, even with
// a selection or the older automatic-image settings enabled. Pictures enter
// only through the composer's paste or drop path.
func TestShortcutsDoNotAttachAutomaticImages(t *testing.T) {
	for _, tc := range []struct {
		name                    string
		kind                    store.Kind
		box, typed, clip, image bool
		selection               string
	}{
		{name: "input card", box: true, clip: true},
		{name: "input card typed", box: true, typed: true, clip: true},
		{name: "direct rewrite", clip: true},
		{name: "window only"},
		{name: "selected image", box: true, image: true},
		{name: "translate selection", kind: store.KindTranslate, selection: "selected text"},
		{name: "translate clipboard", kind: store.KindTranslate, clip: true},
		{name: "transcribe cleanup", kind: store.KindTranscribe, clip: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			answer := "We ship on Friday."
			if kind := tc.kind; kind == store.KindTranslate {
				answer = "你好"
			}
			model := &fakeLLM{text: answer}
			var clipboardReads, windowReads int
			h := newHarness(t, &fakeFile{text: "make it polite"}, model, func(c *Config, s *settings.Settings) {
				selector := &fakeSelector{text: tc.selection}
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
			kind := tc.kind
			if kind == "" {
				kind = store.KindRewrite
			}
			req := StartRequest{Kind: kind, Box: tc.box, Target: slack}
			if tc.typed {
				req.Text = &TextInput{Raw: "make it polite"}
			}
			id, err := h.m.Start(req)
			if err != nil {
				t.Fatal(err)
			}
			if !tc.typed && tc.selection == "" {
				h.speak(id, 3)
			}
			end := h.rec.wait(t)
			if end.State != Done || end.Result != answer {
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

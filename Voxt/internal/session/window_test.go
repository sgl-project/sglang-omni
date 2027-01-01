package session

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestWindowPicture: no feature captures the target window automatically,
// even with Privacy.SendWindow on. Transcribe clean-up still calls no model
// without clean-up; every request stays text-only.
func TestWindowPicture(t *testing.T) {
	jpeg := []byte{0xff, 0xd8, 'w', 0xff, 0xd9}
	for _, tc := range []struct {
		name    string
		on      bool
		try     bool
		err     error
		kind    store.Kind
		want    [][]byte
		global  bool
		cleanup appctx.Cleanup
	}{
		{"transcribe", true, false, nil, store.KindTranscribe, nil, true, ""},
		{"transcribe without clean-up", true, false, nil, store.KindTranscribe, nil, false, ""},
		{"translate", true, false, nil, store.KindTranslate, nil, true, ""},
		{"off", false, false, nil, store.KindTranscribe, nil, true, ""},
		{"a try", true, true, nil, store.KindTranscribe, nil, true, ""},
		{"no permission", true, false, errors.New("permission_denied"), store.KindTranscribe, nil, true, ""},
		{"per-app on with the global off", true, false, nil, store.KindTranscribe, nil, false, appctx.CleanupOn},
		{"per-app off with the global on", true, false, nil, store.KindTranscribe, nil, true, appctx.CleanupOff},
	} {
		t.Run(tc.name, func(t *testing.T) {
			answer := "Hello."
			if tc.kind == store.KindTranslate {
				answer = "你好"
			}
			noClean := tc.kind == store.KindTranscribe && !tc.global && tc.cleanup == "" ||
				tc.cleanup != "" && !tc.cleanup.Enabled(tc.global)
			model := &fakeLLM{text: answer}
			var pids []int
			h := newHarness(t, &fakeFile{text: "hello"}, model, func(c *Config, s *settings.Settings) {
				s.Features.Transcribe.Enhance = tc.global
				s.Privacy.SendWindow = tc.on
				if tc.cleanup != "" {
					rules := appctx.Rules{Groups: []appctx.Group{{ID: "g-chat", Enabled: true, TranscribeCleanup: tc.cleanup,
						Apps: []appctx.App{{BundleID: slack.BundleID, Name: "Slack"}}, Features: appctx.Features{Transcribe: true}}}}
					c.Scene = &SceneConfig{Rules: func() (appctx.Rules, bool) { return rules, true }}
				}
				c.Window = func(_ context.Context, pid int) ([]byte, error) {
					pids = append(pids, pid)
					if tc.err != nil {
						return nil, tc.err
					}
					return jpeg, nil
				}
			})
			id, err := h.m.Start(StartRequest{Kind: tc.kind, Target: slack, Try: tc.try})
			if err != nil {
				t.Fatal(err)
			}
			h.speak(id, 3)
			if end := h.rec.wait(t); end.State != Done {
				t.Fatalf("end %s %+v", end.State, end.Problem)
			}
			reqs := model.requests()
			if len(reqs) == 0 && !noClean {
				t.Fatal("no request to the language model")
			}
			for _, r := range reqs {
				if !equalBytes(r.Images, tc.want) {
					t.Errorf("images %q, want %q", r.Images, tc.want)
				}
			}
			if len(pids) != 0 {
				t.Errorf("pictures taken of %v, want none", pids)
			}
		})
	}
}

// TestClipboardImage: Rewrite never reads the clipboard or captures the
// window on its own, even with the legacy automatic-image settings on.
// A newly selected image still follows the existing selection rules;
// Translate and a try never read the clipboard either.
func TestClipboardImage(t *testing.T) {
	clip, selected, shot := []byte{0xff, 0xd8, 'A', 0xff, 0xd9}, []byte{0xff, 0xd8, 'B', 0xff, 0xd9}, []byte{0xff, 0xd8, 'w', 0xff, 0xd9}
	for _, tc := range []struct {
		name          string
		kind          store.Kind
		on, window    bool
		try           bool
		noSel         bool
		selection     string
		copyText      string
		copiedImage   []byte
		withSelection bool
		legacy        bool
		previous      []compose.Turn
		pic           []byte
		err           error
		want          [][]byte
		wantReadClip  bool
	}{
		{name: "upgraded settings stay text-only", kind: store.KindRewrite, on: true, legacy: true, pic: clip, wantReadClip: false},
		{name: "a fresh selection sends no picture", kind: store.KindRewrite, on: true, pic: clip, wantReadClip: false},
		{name: "the same selection on a follow-up sends no picture", kind: store.KindRewrite, on: true, previous: []compose.Turn{{Selection: "ship friday?"}}, pic: clip, wantReadClip: false},
		{name: "a copied image placeholder stays text-only", kind: store.KindRewrite, on: true, copyText: "[Image]", copiedImage: selected, pic: clip, wantReadClip: false},
		{name: "literal placeholder text through Accessibility sends no picture", kind: store.KindRewrite, on: true, selection: "[Image]", pic: clip, wantReadClip: false},
		{name: "literal placeholder text through copy sends no picture", kind: store.KindRewrite, on: true, copyText: "[Image]", pic: clip, wantReadClip: false},
		{name: "undecodable placeholder text sends no earlier picture", kind: store.KindRewrite, on: true, copyText: "[Image]", withSelection: true, pic: clip, wantReadClip: false},
		{name: "deliberate text and image sends the copied image", kind: store.KindRewrite, on: true, selection: "chart caption", withSelection: true, pic: clip, wantReadClip: false},
		{name: "newly copied text and image stays text-only", kind: store.KindRewrite, on: true, copyText: "caption [Image]", copiedImage: selected, withSelection: true, pic: clip, wantReadClip: false},
		{name: "privacy off drops an image placeholder", kind: store.KindRewrite, copyText: "[Image]", copiedImage: selected, pic: clip, wantReadClip: false},
		{name: "privacy off drops mixed content even with text and image on", kind: store.KindRewrite, copyText: "caption [Image]", copiedImage: selected, withSelection: true, pic: clip, wantReadClip: false},
		{name: "no selection: the picture goes", kind: store.KindRewrite, on: true, noSel: true, pic: clip, wantReadClip: false},
		{name: "off", kind: store.KindRewrite, pic: clip},
		{name: "wins over the window", kind: store.KindRewrite, on: true, window: true, noSel: true, pic: clip, wantReadClip: false},
		{name: "no picture: the window", kind: store.KindRewrite, on: true, window: true, wantReadClip: false},
		{name: "reading fails", kind: store.KindRewrite, on: true, err: errors.New("helper gone"), wantReadClip: false},
		{name: "a try", kind: store.KindRewrite, on: true, try: true, pic: clip},
		{name: "translate", kind: store.KindTranslate, on: true, pic: clip},
	} {
		t.Run(tc.name, func(t *testing.T) {
			answer := "We ship on Friday."
			if tc.kind == store.KindTranslate {
				answer = "我们周五发布。"
			}
			model := &fakeLLM{text: answer}
			sel := &fakeSelector{text: "ship friday?"}
			if tc.noSel {
				sel = &fakeSelector{}
			}
			if tc.selection != "" {
				sel.text = tc.selection
			}
			if tc.copyText != "" {
				sel = &fakeSelector{copyText: tc.copyText, copyImage: tc.copiedImage}
			}
			var reads, selBefore int
			h := newHarness(t, &fakeFile{text: "make it polite"}, model, func(c *Config, s *settings.Settings) {
				c.Select = sel
				s.Privacy.SendClipboardImage, s.Privacy.SendWindow = tc.on, tc.window
				if tc.legacy {
					s.Version = 1
					var document map[string]any
					raw, _ := json.Marshal(s)
					if err := json.Unmarshal(raw, &document); err != nil {
						t.Fatal(err)
					}
					delete(document["privacy"].(map[string]any), "sendClipboardImageWithSelection")
					raw, _ = json.Marshal(document)
					migrated, err := settings.Migrate(raw)
					if err != nil {
						t.Fatal(err)
					}
					*s = migrated
				} else {
					s.Privacy.SendClipboardImageWithSelection = tc.withSelection
				}
				c.Window = func(context.Context, int) ([]byte, error) { return shot, nil }
				c.ClipboardImage = func(context.Context) ([]byte, error) {
					sel.mu.Lock()
					reads, selBefore = reads+1, len(sel.calls)
					sel.mu.Unlock()
					return tc.pic, tc.err
				}
			})
			id, err := h.m.Start(StartRequest{Kind: tc.kind, Target: slack, Try: tc.try, Previous: tc.previous})
			if err != nil {
				t.Fatal(err)
			}
			if tc.kind == store.KindRewrite {
				h.speak(id, 3)
			}
			if end := h.rec.wait(t); end.State != Done || end.Result != answer {
				t.Fatalf("end %s %q %+v", end.State, end.Result, end.Problem)
			}
			reqs := model.requests()
			if len(reqs) == 0 {
				t.Fatal("no request to the language model")
			}
			for _, r := range reqs {
				if !equalBytes(r.Images, tc.want) {
					t.Errorf("images %q, want %q", r.Images, tc.want)
				}
			}
			if (reads == 1) != tc.wantReadClip || reads > 1 || selBefore != 0 {
				t.Errorf("clipboard read %d times, after %d selection reads", reads, selBefore)
			}
		})
	}
}

// equalBytes reports whether two lists of pictures hold the same bytes.
func equalBytes(a, b [][]byte) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if !bytes.Equal(a[i], b[i]) {
			return false
		}
	}
	return true
}

// TestBoxImages: a Rewrite sent from the input box attaches only the box's
// own pictures, required. An empty box attaches nothing automatically,
// whatever the legacy clipboard and window settings say.
func TestBoxImages(t *testing.T) {
	box1, box2 := []byte{0xff, 0xd8, '1', 0xff, 0xd9}, []byte{0xff, 0xd8, '2', 0xff, 0xd9}
	clip, shot := []byte{0xff, 0xd8, 'c', 0xff, 0xd9}, []byte{0xff, 0xd8, 'w', 0xff, 0xd9}
	for _, tc := range []struct {
		name                 string
		images               [][]byte
		clipOn, windowOn     bool
		clip                 []byte
		want                 [][]byte
		wantHint             string
		wantReadClip, wantSh bool
	}{
		{name: "box pictures win", images: [][]byte{box1, box2}, clipOn: true, windowOn: true, clip: clip,
			want: [][]byte{box1, box2}, wantHint: "box"},
		{name: "empty box attaches no automatic image", clipOn: true, windowOn: true, clip: clip,
			wantHint: ""},
		{name: "empty box with legacy window setting", windowOn: true, wantHint: ""},
		{name: "empty box, nothing on", wantHint: ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			model := &fakeLLM{text: "We ship on Friday."}
			var reads, shots int
			h := newHarness(t, &fakeFile{text: "unused"}, model, func(c *Config, s *settings.Settings) {
				s.Privacy.SendClipboardImage, s.Privacy.SendWindow = tc.clipOn, tc.windowOn
				c.Window = func(context.Context, int) ([]byte, error) { shots++; return shot, nil }
				c.ClipboardImage = func(context.Context) ([]byte, error) { reads++; return tc.clip, nil }
			})
			if _, err := h.m.Start(StartRequest{Kind: store.KindRewrite, Box: true, Target: slack,
				Text: &TextInput{Raw: "make it polite", Selection: "ship friday?"}, Images: tc.images}); err != nil {
				t.Fatal(err)
			}
			end := h.rec.wait(t)
			if end.State != Done || end.Result != "We ship on Friday." {
				t.Fatalf("end %s %q %+v", end.State, end.Result, end.Problem)
			}
			if end.ImageHint != tc.wantHint {
				t.Errorf("hint %q, want %q", end.ImageHint, tc.wantHint)
			}
			reqs := model.requests()
			if len(reqs) != 1 {
				t.Fatalf("%d requests", len(reqs))
			}
			if !equalBytes(reqs[0].Images, tc.want) {
				t.Errorf("images %q, want %q", reqs[0].Images, tc.want)
			}
			if wantRequired := len(tc.images) > 0; reqs[0].ImagesRequired != wantRequired {
				t.Errorf("required %v, want %v", reqs[0].ImagesRequired, wantRequired)
			}
			if reads != b2i(tc.wantReadClip) || shots != b2i(tc.wantSh) {
				t.Errorf("clipboard reads %d, window pictures %d", reads, shots)
			}
		})
	}
}

func b2i(b bool) int {
	if b {
		return 1
	}
	return 0
}

// TestImageHintClearedWhenDropped: the model refused the picture and
// answered from the text alone (llm.Response.ImagesDropped); the card
// must not claim a picture went with the request.
func TestImageHintClearedWhenDropped(t *testing.T) {
	model := &fakeLLM{text: "We ship on Friday.", drop: true}
	h := newHarness(t, &fakeFile{text: "unused"}, model, func(c *Config, s *settings.Settings) {
		s.Privacy.SendWindow = true
		c.Window = func(context.Context, int) ([]byte, error) { return []byte{0xff, 0xd8, 'w', 0xff, 0xd9}, nil }
	})
	if _, err := h.m.Start(StartRequest{Kind: store.KindRewrite, Box: true, Target: slack,
		Text: &TextInput{Raw: "make it polite", Selection: "ship friday?"}}); err != nil {
		t.Fatal(err)
	}
	end := h.rec.wait(t)
	if end.State != Done || end.ImageHint != "" {
		t.Fatalf("end %s hint %q", end.State, end.ImageHint)
	}
}

// TestBoxInput: the input box's session records and reads the selection
// as ever; when the answer is asked for, the box's typed text and
// pictures (Config.BoxInput) go with it, the pictures required, the
// window's never taken, in one fixed order: the selection, the typed
// text, the spoken instruction. A send again (Text) carries the same
// bytes in the same position, so the server's prefix cache reuses them.
func TestBoxInput(t *testing.T) {
	box1, box2 := []byte{0xff, 0xd8, '1', 0xff, 0xd9}, []byte{0xff, 0xd8, '2', 0xff, 0xd9}
	shot := []byte{0xff, 0xd8, 'w', 0xff, 0xd9}
	model := &fakeLLM{text: "We ship on Friday."}
	sel := &fakeSelector{text: "ship friday?"}
	var shots int
	h := newHarness(t, &fakeFile{text: "make it polite"}, model, func(c *Config, s *settings.Settings) {
		c.Select = sel
		s.Privacy.SendWindow, s.Privacy.SendClipboardImage = true, true
		c.Window = func(context.Context, int) ([]byte, error) { shots++; return shot, nil }
		c.ClipboardImage = func(context.Context) ([]byte, error) { return nil, nil }
		c.BoxInput = func(context.Context) (string, [][]byte, error) {
			return "and cc the team", [][]byte{box1, box2}, nil
		}
	})
	id, err := h.m.Start(StartRequest{Kind: store.KindRewrite, Box: true, Target: slack})
	if err != nil {
		t.Fatal(err)
	}
	h.speak(id, 3)
	end := h.rec.wait(t)
	if end.State != Done || end.Result != "We ship on Friday." {
		t.Fatalf("end %s %q %+v", end.State, end.Result, end.Problem)
	}
	if end.ImageHint != "box" || end.Typed != "and cc the team" || end.Selection != "ship friday?" {
		t.Errorf("hint %q, typed %q, selection %q", end.ImageHint, end.Typed, end.Selection)
	}
	want := "<selected_text>\nship friday?\n</selected_text>\n\n<typed_text>\nand cc the team\n</typed_text>\n\n<instruction>\nmake it polite\n</instruction>"
	reqs := model.requests()
	if len(reqs) != 1 {
		t.Fatalf("%d requests", len(reqs))
	}
	if user := reqs[0].Messages[len(reqs[0].Messages)-1].Content; user != want {
		t.Errorf("user message:\n%s", user)
	}
	if wantChars := len("ship friday?" + "and cc the team" + "make it polite"); reqs[0].InputChars != wantChars {
		t.Errorf("input chars %d, want %d", reqs[0].InputChars, wantChars)
	}
	if !equalBytes(reqs[0].Images, [][]byte{box1, box2}) || !reqs[0].ImagesRequired {
		t.Errorf("images %q, required %v", reqs[0].Images, reqs[0].ImagesRequired)
	}
	if shots != 0 {
		t.Errorf("%d window pictures taken, want none", shots)
	}
	// A send again (Text): the same bytes in the same position.
	if _, err := h.m.Start(StartRequest{Kind: store.KindRewrite, Box: true, Target: slack,
		Text: &TextInput{Raw: "make it polite", Selection: "ship friday?", Typed: "and cc the team"}}); err != nil {
		t.Fatal(err)
	}
	if end := h.rec.wait(t); end.State != Done {
		t.Fatalf("resend end %s %+v", end.State, end.Problem)
	}
	reqs = model.requests()
	if len(reqs) != 2 {
		t.Fatalf("%d requests after the resend", len(reqs))
	}
	if !equalBytes(reqs[1].Images, reqs[0].Images) || !reqs[1].ImagesRequired {
		t.Errorf("resend images %q, required %v", reqs[1].Images, reqs[1].ImagesRequired)
	}
	if user := reqs[1].Messages[len(reqs[1].Messages)-1].Content; user != want {
		t.Errorf("resend's user message:\n%s", user)
	}
	if shots != 0 {
		t.Errorf("%d window pictures taken, want none", shots)
	}
}

// TestBoxInputTypedOnly: with nothing selected, the box's typed text is
// the source (the selection's place); an empty box is the speech alone,
// as ever.
func TestBoxInputTypedOnly(t *testing.T) {
	for _, tc := range []struct {
		name, typed string
		wantUser    string
		wantFormat  llm.Format
	}{
		{"typed text is the source", "a rough draft", "<selected_text>\na rough draft\n</selected_text>\n\n<instruction>\nmake it polite\n</instruction>", llm.FormatText},
		{"an empty box is the speech", "", "<instruction>\nmake it polite\n</instruction>", llm.FormatJSON},
	} {
		t.Run(tc.name, func(t *testing.T) {
			model := &fakeLLM{text: "We ship on Friday."}
			if tc.wantFormat == llm.FormatJSON {
				model.text = `{"title":"Friday","content":"We ship on Friday."}`
			}
			h := newHarness(t, &fakeFile{text: "make it polite"}, model, func(c *Config, s *settings.Settings) {
				c.Select = &fakeSelector{}
				c.BoxInput = func(context.Context) (string, [][]byte, error) { return tc.typed, nil, nil }
			})
			id, err := h.m.Start(StartRequest{Kind: store.KindRewrite, Box: true, Target: slack})
			if err != nil {
				t.Fatal(err)
			}
			h.speak(id, 3)
			if end := h.rec.wait(t); end.State != Done {
				t.Fatalf("end %s %+v", end.State, end.Problem)
			}
			reqs := model.requests()
			if len(reqs) != 1 {
				t.Fatalf("%d requests", len(reqs))
			}
			if user := reqs[0].Messages[len(reqs[0].Messages)-1].Content; user != tc.wantUser {
				t.Errorf("user message:\n%s", user)
			}
			if reqs[0].Format != tc.wantFormat {
				t.Errorf("format %v, want %v", reqs[0].Format, tc.wantFormat)
			}
		})
	}
}

// TestFollowUpKeepsEarlierPictures: a picture added to a follow-up goes after
// those of the turns before it, and the time limit counts them all.
func TestFollowUpKeepsEarlierPictures(t *testing.T) {
	one, two := append([]byte{0xff, 0xd8, 0xff}, make([]byte, 300_000)...), []byte{0xff, 0xd8, 0xff, '2'}
	model := &fakeLLM{text: "The first is larger."}
	h := newHarness(t, &fakeFile{text: "compare it with the first"}, model, func(c *Config, s *settings.Settings) {
		c.BoxInput = func(context.Context) (string, [][]byte, error) { return "", [][]byte{two}, nil }
		c.WriteTimeout = time.Minute
	})
	id, err := h.m.Start(StartRequest{Kind: store.KindRewrite, Box: true, Target: slack, Images: [][]byte{one},
		Previous: []compose.Turn{{Instruction: "what is it", Answer: compose.Answer{Content: "A chart."}}}})
	if err != nil {
		t.Fatal(err)
	}
	h.speak(id, 3)
	if end := h.rec.wait(t); end.State != Done {
		t.Fatalf("end %s %+v", end.State, end.Problem)
	}
	last := model.requests()[len(model.requests())-1]
	if !equalBytes(last.Images, [][]byte{one, two}) {
		t.Errorf("%d pictures went", len(last.Images))
	}
	if want := time.Minute + 20*time.Second + 3*time.Second; last.Timeout < want {
		t.Errorf("the time limit is %v, want at least %v", last.Timeout, want)
	}
}

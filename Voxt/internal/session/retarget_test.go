package session

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestRetarget: a language chosen while a translation records is what the
// words go into, also when they were said in it; it stays through a switch
// away and back, and another feature has no target to change.
func TestRetarget(t *testing.T) {
	h := newHarness(t, &fakeFile{text: "see you at five"}, &fakeLLM{text: "5時に会いましょう"}, func(c *Config, s *settings.Settings) {
		s.Features.Translate.ShowCard = false
	})
	id, err := h.m.Start(StartRequest{Kind: store.KindTranscribe, Target: slack})
	if err != nil {
		t.Fatal(err)
	}
	h.waitRecorded(2)
	if h.m.Retarget(id, "ja") {
		t.Fatal("a dictation took a target language")
	}
	h.m.Switch(id, store.KindTranslate)
	if !h.m.Retarget(id, "ja") || h.m.Current().TargetLanguage != "ja" {
		t.Fatalf("target %q", h.m.Current().TargetLanguage)
	}
	h.m.Switch(id, store.KindTranscribe)
	h.m.Switch(id, store.KindTranslate)
	h.speak(id, 5)
	if end := h.rec.wait(t); end.TargetLanguage != "ja" || end.Result != "5時に会いましょう" {
		t.Errorf("end %+v", end)
	}
	if h.m.Retarget(id, "en") {
		t.Error("an ended session took a target language")
	}
}

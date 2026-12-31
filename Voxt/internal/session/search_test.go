package session

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestVoiceSearchIsolation(t *testing.T) {
	h := newHarness(t, &fakeFile{text: "laptop prices"}, nil, func(_ *Config, s *settings.Settings) { s.Features.Transcribe.Enhance = true })
	id, e := h.m.Start(StartRequest{Kind: store.KindTranscribe, WebSearch: true})
	if e != nil {
		t.Fatal(e)
	}
	h.speak(id, 5)
	end := h.rec.wait(t)
	if end.State != Done || end.Raw != "laptop prices" || !end.Try || end.Inserted || end.Card || len(h.text.pastes()) != 0 || len(h.hist.all()) != 0 || h.m.Last() != "" {
		t.Fatalf("search escaped its panel: %+v", end)
	}
}

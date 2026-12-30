package main

import (
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestOMLXOnlyOnMacs: oMLX serves models on Macs with Apple silicon, so
// Settings › Models offers it there and not on Windows, where one set up
// already (settings imported from a Mac) still shows, to be changed or
// removed. Ollama and LM Studio stay everywhere.
func TestOMLXOnlyOnMacs(t *testing.T) {
	was := omlxHere
	t.Cleanup(func() { omlxHere = was })
	ids := func(s settings.Settings) []string {
		var out []string
		for _, sv := range services(local.LLM, s) {
			out = append(out, sv.id)
		}
		return out
	}
	omlxHere = true
	if got := ids(settings.Settings{}); !slices.Contains(got, "omlx") {
		t.Errorf("on a Mac: %v, want oMLX", got)
	}
	omlxHere = false
	got := ids(settings.Settings{})
	if slices.Contains(got, "omlx") || !slices.Contains(got, "ollama") || !slices.Contains(got, "lmstudio") {
		t.Errorf("on Windows: %v, want Ollama and LM Studio without oMLX", got)
	}
	var s settings.Settings
	providers.Put(&s, settings.Provider{ID: "omlx", Model: "Qwen3-Coder-Next-8bit"})
	if got := ids(s); !slices.Contains(got, "omlx") {
		t.Errorf("on Windows with oMLX set up: %v, want it kept", got)
	}
}

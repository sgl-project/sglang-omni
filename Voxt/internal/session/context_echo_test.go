package session

import (
	"context"
	"os"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/omni"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni/omnitest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestMain(m *testing.M) {
	if omnitest.Enabled() {
		omnitest.Main()
	}
	os.Exit(m.Run())
}

const sessionContextPrompt = "园艺介绍包括土壤、花卉、浇水、施肥和修剪。"

func sessionFakeASR(t *testing.T) *omni.ASR {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	rt := omni.NewRuntime(omni.Config{Binary: exe, Env: omnitest.Env(omnitest.Opts{Text: sessionContextPrompt, NoPromptText: " "}), StartTimeout: 10 * time.Second})
	t.Cleanup(rt.Close)
	a, err := omni.NewASR(rt, omni.ASRAccurate, t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	return a
}

func TestUtteranceSilenceContextFake(t *testing.T) {
	a := sessionFakeASR(t)
	h := newHarness(t, &fakeFile{}, nil, func(cfg *Config, s *settings.Settings) {
		s.Dictionary.SpeechContext = sessionContextPrompt
		s.General.MainLanguage = "zh"
		cfg.ResolveASR = func(context.Context, Kind, settings.Settings) ASRReadiness {
			return ASRReadiness{ASR: a, ASRInfo: Model{ID: omni.ASRAccurate}}
		}
	})
	text, err := h.m.Utterance(t.Context(), make([]byte, 16000*2), omni.ASRAccurate, []string{"SGLive"})
	if err != nil {
		t.Fatal(err)
	}
	if text != "" {
		t.Fatalf("Utterance produced context text %q", text)
	}
}

func TestRetrySilenceContextFake(t *testing.T) {
	a := sessionFakeASR(t)
	h, entry := retryHarness(t, a, nil, false)
	s := h.m.cfg.Settings()
	s.Dictionary.SpeechContext = sessionContextPrompt
	s.General.MainLanguage = "zh"
	h.m.cfg.Settings = func() settings.Settings { return s }
	out, err := h.m.Retry(t.Context(), RetryRequest{Entry: entry})
	if out.RawText != "" {
		t.Fatalf("Retry raw_text = %q", out.RawText)
	}
	if out.Result != "" {
		t.Fatalf("Retry result = %q", out.Result)
	}
	if err == nil {
		t.Fatal("Retry unexpectedly succeeded with empty raw_text")
	}
}

func TestSilenceResultDoesNotCallLLM(t *testing.T) {
	a := sessionFakeASR(t)
	llm := &fakeLLM{text: "should not be called"}
	h := newHarness(t, a, llm, func(cfg *Config, s *settings.Settings) {
		s.Dictionary.SpeechContext = sessionContextPrompt
		s.General.MainLanguage = "zh"
		s.Features.Transcribe.Enhance = true
		cfg.ResolveASR = func(context.Context, Kind, settings.Settings) ASRReadiness {
			return ASRReadiness{ASR: a, ASRInfo: Model{ID: omni.ASRAccurate}}
		}
	})
	id := h.start()
	h.speak(id, 5)
	h.rec.wait(t)
	if requests := llm.requests(); len(requests) != 0 {
		t.Fatalf("empty recognition result triggered %d LLM requests", len(requests))
	}
}

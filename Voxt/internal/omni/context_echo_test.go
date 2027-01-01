package omni

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni/omnitest"
)

const contextEchoPrompt = "园艺介绍包括土壤、花卉、浇水、施肥和修剪。"

func contextEchoASR(t *testing.T, text, noPrompt string) *ASR {
	t.Helper()
	f := newFake(t, omnitest.Opts{Text: text, NoPromptText: noPrompt}, nil)
	return f.asr(t, ASRAccurate)
}

func TestSilenceContextEchoKeepsRealSpeech(t *testing.T) {
	a := contextEchoASR(t, "用户真说的话。"+contextEchoPrompt, "用户真说的话。")
	res, err := a.Transcribe(context.Background(), asr.FileRequest{Audio: make([]byte, 16000*2), Format: "pcm", SampleRate: 16000, Lang: "zh", Prompt: contextEchoPrompt})
	if err != nil {
		t.Fatal(err)
	}
	if res.Text != "用户真说的话。" {
		t.Fatalf("text = %q", res.Text)
	}
}

func TestSilenceContextEchoDropsOnlyTheEcho(t *testing.T) {
	a := contextEchoASR(t, contextEchoPrompt, " ")
	res, err := a.Transcribe(context.Background(), asr.FileRequest{Audio: make([]byte, 16000*2), Format: "pcm", SampleRate: 16000, Lang: "zh", Prompt: contextEchoPrompt})
	if err != nil {
		t.Fatal(err)
	}
	if res.Text != "" {
		t.Fatalf("text = %q", res.Text)
	}
}

func TestSilenceContextEchoKeepsRealShortWords(t *testing.T) {
	for _, word := range []string{"停", "SGLive", "园艺"} {
		a := contextEchoASR(t, word, word)
		res, err := a.Transcribe(context.Background(), asr.FileRequest{Audio: make([]byte, 16000*2), Format: "pcm", SampleRate: 16000, Lang: "zh", Prompt: contextEchoPrompt})
		if err != nil {
			t.Fatal(err)
		}
		if res.Text != word {
			t.Fatalf("word %q became %q", word, res.Text)
		}
	}
}

func TestSilenceContextEchoPlainFailureReturnsError(t *testing.T) {
	f := newFake(t, omnitest.Opts{Text: contextEchoPrompt, FailAt: 2}, nil)
	a := f.asr(t, ASRAccurate)
	_, err := a.Transcribe(context.Background(), asr.FileRequest{Audio: make([]byte, 16000*2), Format: "pcm", SampleRate: 16000, Lang: "zh", Prompt: contextEchoPrompt})
	if err == nil {
		t.Fatal("plain re-listen failure was silently converted to an empty result")
	}
}

func TestSilenceContextEchoCleansPlainRequest(t *testing.T) {
	f := newFake(t, omnitest.Opts{Text: contextEchoPrompt, NoPromptText: " "}, nil)
	a := f.asr(t, ASRAccurate)
	_, err := a.Transcribe(context.Background(), asr.FileRequest{Audio: make([]byte, 16000*2), Format: "pcm", SampleRate: 16000, Lang: "zh", Prompt: contextEchoPrompt})
	if err != nil {
		t.Fatal(err)
	}
	records := f.records("final")
	if len(records) != 2 {
		t.Fatalf("final requests = %d", len(records))
	}
	fields := records[1].Fields
	for _, key := range []string{"prompt", "language", "guessed_text", "realtime_session"} {
		if fields[key] != "" {
			t.Fatalf("plain request still has %s=%q", key, fields[key])
		}
	}
}

func TestSilenceContextEchoLongNoise(t *testing.T) {
	for _, secs := range []int{20, 60} {
		a := contextEchoASR(t, strings.Repeat(contextEchoPrompt, 11), " ")
		res, err := a.Transcribe(context.Background(), asr.FileRequest{Audio: make([]byte, secs*16000*2), Format: "pcm", SampleRate: 16000, Lang: "zh", Prompt: strings.Repeat(contextEchoPrompt, 11)})
		if err != nil {
			t.Fatal(err)
		}
		if res.Text != "" {
			t.Fatalf("noise %ds produced %q", secs, res.Text)
		}
	}
}

func TestSilenceContextEchoThreeTierPrevention(t *testing.T) {
	file := func(pcm []byte, keepSilence bool) asr.FileRequest {
		return asr.FileRequest{Audio: pcm, Format: "pcm", SampleRate: 16000, Lang: "zh", Prompt: contextEchoPrompt, KeepSilence: keepSilence, Utterance: keepSilence}
	}
	t.Run("no speech at 0.2 skips ordinary dictation", func(t *testing.T) {
		f := newFake(t, omnitest.Opts{Text: contextEchoPrompt}, nil)
		a := qwenWithVAD(t, f)
		res, err := a.Transcribe(context.Background(), file(silence(2*time.Second), false))
		if err != nil || res.Text != "" || len(f.records("final")) != 0 {
			t.Fatalf("text=%q err=%v finals=%d", res.Text, err, len(f.records("final")))
		}
	})
	t.Run("no speech at 0.2 recognises Utterance without prompt or language", func(t *testing.T) {
		f := newFake(t, omnitest.Opts{Text: contextEchoPrompt}, nil)
		a := qwenWithVAD(t, f)
		res, err := a.Transcribe(context.Background(), file(silence(2*time.Second), true))
		if err != nil || res.Text != contextEchoPrompt {
			t.Fatalf("text=%q err=%v", res.Text, err)
		}
		records := f.records("final")
		if len(records) == 0 || records[0].Fields["prompt"] != "" || records[0].Fields["language"] != "" {
			t.Fatalf("finals=%+v", records)
		}
	})
	t.Run("speech at 0.2 but not at the stricter threshold", func(t *testing.T) {
		f := newFake(t, omnitest.Opts{Text: contextEchoPrompt}, nil)
		a := qwenWithVAD(t, f)
		pcm := append(silence(time.Second), tone(150*time.Millisecond, 0.3)...)
		pcm = append(pcm, silence(2*time.Second)...)
		res, err := a.Transcribe(context.Background(), file(pcm, false))
		if err != nil || res.Text != contextEchoPrompt {
			t.Fatalf("text=%q err=%v", res.Text, err)
		}
		records := f.records("final")
		if len(records) == 0 || records[0].Fields["prompt"] != "" || records[0].Fields["language"] != "" {
			t.Fatalf("finals=%+v", records)
		}
	})
	t.Run("speech at both thresholds keeps the prompt", func(t *testing.T) {
		f := newFake(t, omnitest.Opts{Text: contextEchoPrompt}, nil)
		a := qwenWithVAD(t, f)
		res, err := a.Transcribe(context.Background(), file(tone(time.Second, 0.3), false))
		if err != nil || res.Text != contextEchoPrompt {
			t.Fatalf("text=%q err=%v", res.Text, err)
		}
		records := f.records("final")
		if len(records) == 0 || records[0].Fields["prompt"] != contextEchoPrompt || records[0].Fields["language"] != "zh" {
			t.Fatalf("finals=%+v", records)
		}
	})
}

func TestMossContextEchoUsesOnlySupportedDictionary(t *testing.T) {
	a := newFake(t, omnitest.Opts{Text: "园艺上下文", NoPromptText: " "}, withServers(t, "moss_transcribe_diarize_server")).asr(t, ASRMoss)
	res, err := a.Transcribe(context.Background(), asr.FileRequest{Audio: make([]byte, 16000*2), Format: "pcm", SampleRate: 16000, Lang: "zh", Hints: []string{"园艺上下文"}})
	if err != nil {
		t.Fatal(err)
	}
	if res.Text != "" {
		t.Fatalf("Moss dictionary echo = %q", res.Text)
	}
}

func TestMossUnrelatedHallucinationIsNotRecognised(t *testing.T) {
	a := newFake(t, omnitest.Opts{Text: "无关幻觉", NoPromptText: "无关幻觉"}, withServers(t, "moss_transcribe_diarize_server")).asr(t, ASRMoss)
	res, err := a.Transcribe(context.Background(), asr.FileRequest{Audio: make([]byte, 16000*2), Format: "pcm", SampleRate: 16000, Lang: "zh"})
	if err != nil {
		t.Fatal(err)
	}
	if res.Text != "" {
		t.Fatalf("Moss unrelated hallucination = %q", res.Text)
	}
}

func TestFastModelPartialContextEcho(t *testing.T) {
	a := newFake(t, omnitest.Opts{Text: "浇水、施肥和修剪。", NoPromptText: " "}, nil).asr(t, ASRFast)
	res, err := a.Transcribe(context.Background(), asr.FileRequest{Audio: make([]byte, 16000*2), Format: "pcm", SampleRate: 16000, Lang: "zh", Prompt: contextEchoPrompt})
	if err != nil {
		t.Fatal(err)
	}
	if res.Text != "" {
		t.Fatalf("0.6B partial context echo = %q", res.Text)
	}
}

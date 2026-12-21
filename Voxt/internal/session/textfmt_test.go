package session

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestTranscribeDeterministicFormatting(t *testing.T) {
	tests := []struct {
		name        string
		enhance     bool
		punctuation string
		spacing     string
		asrText     string
		llmText     string
		want        string
	}{
		{
			name:        "with llm cleanup add spaces and no end punct",
			enhance:     true,
			punctuation: settings.PunctuationNoEnd,
			spacing:     settings.SpacingAdd,
			asrText:     "明天是5月20日顺便测试dark mode",
			llmText:     "明天是5月20日，顺便测试dark mode。",
			want:        "明天是 5 月 20 日，顺便测试 dark mode",
		},
		{
			name:        "without llm cleanup remove spaces and no end punct",
			enhance:     false,
			punctuation: settings.PunctuationNoEnd,
			spacing:     settings.SpacingRemove,
			asrText:     "我试了 VoxtNew ，感觉 Demo 的 v2 版本不错！",
			want:        "我试了VoxtNew ，感觉Demo的v2版本不错",
		},
		{
			name:        "no end punct strips question mark and keeps colon",
			enhance:     true,
			punctuation: settings.PunctuationNoEnd,
			spacing:     settings.SpacingAdd,
			asrText:     "你今天有空做code review吗",
			llmText:     "标题：\n你今天有空做code review吗？",
			want:        "标题：\n你今天有空做 code review 吗",
		},
		{
			name:        "default off leaves existing mixed spacing untouched",
			enhance:     true,
			punctuation: settings.PunctuationKeep,
			spacing:     settings.SpacingOff,
			asrText:     "请发到 user@example.com，还有v2版本。",
			llmText:     "请发到 user@example.com，还有v2版本。",
			want:        "请发到 user@example.com，还有v2版本。",
		},
		{
			name:        "keep all preserves short sentence punctuation",
			enhance:     true,
			punctuation: settings.PunctuationKeep,
			spacing:     settings.SpacingRemove,
			asrText:     "好的",
			llmText:     "好的。",
			want:        "好的。",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var model LLM
			if tc.enhance {
				model = &fakeLLM{text: tc.llmText}
			}
			h := newHarness(t, &fakeFile{text: tc.asrText}, model, func(_ *Config, s *settings.Settings) {
				s.Features.Transcribe.Enhance = tc.enhance
				s.Features.Transcribe.SetPunctuationMode(tc.punctuation)
				s.Features.Transcribe.SetSpacingMode(tc.spacing)
			})
			id := h.start()
			h.speak(id, 4)
			end := h.rec.wait(t)
			if end.Result != tc.want {
				t.Fatalf("Result = %q, want %q", end.Result, tc.want)
			}
			// Verify the exact text pasted into the focused app AND stored in history matches.
			pastes := h.text.pastes()
			if len(pastes) != 1 || pastes[0] != tc.want {
				t.Fatalf("pasted = %q, want [%q]", pastes, tc.want)
			}
			h.hist.mu.Lock()
			var histResult string
			if len(h.hist.entries) > 0 {
				histResult = h.hist.entries[len(h.hist.entries)-1].Result
			}
			h.hist.mu.Unlock()
			if histResult != tc.want {
				t.Fatalf("history Result = %q, want %q", histResult, tc.want)
			}
		})
	}
}

func TestTranscribeStreamingAndDictionaryWithFormatting(t *testing.T) {
	asrRaw := "今天上午读了一篇关于阿福的文章，还顺便测了一下听写 app，准备下周用 Sample Tool 做一个 demo。"
	llmOut := "今天上午读了一篇关于Alpha的文章，还顺便测了一下Dictation app，准备下周用 Sample Kit 做一个 demo。"
	want := "今天上午读了一篇关于 Alpha 的文章，还顺便测了一下 Dictation app，准备下周用 Sample Kit 做一个 demo"

	streamer := &fakeStreamer{
		partials: []string{"今天上午读了一篇关于阿福的文章"},
		final:    asrRaw,
	}
	model := &fakeLLM{text: llmOut}
	h := newHarness(t, streamer, model, func(c *Config, s *settings.Settings) {
		s.Features.Transcribe.Enhance = true
		s.Features.Transcribe.SetPunctuationMode(settings.PunctuationNoEnd)
		s.Features.Transcribe.SetSpacingMode(settings.SpacingAdd)
		c.Glossary = func(context.Context) ([]store.Term, error) {
			return []store.Term{
				{Term: "Alpha", Aliases: []string{"阿福"}, Enabled: true},
				{Term: "Dictation", Aliases: []string{"听写"}, Enabled: true},
				{Term: "Sample Kit", Aliases: []string{"Sample Tool"}, Enabled: true},
			}, nil
		}
	})

	id := h.start()
	h.speak(id, 5)
	end := h.rec.wait(t)
	if end.Result != want {
		t.Fatalf("streaming Result =\n%q\nwant:\n%q", end.Result, want)
	}
	pastes := h.text.pastes()
	if len(pastes) != 1 || pastes[0] != want {
		t.Fatalf("pasted = %q, want [%q]", pastes, want)
	}
}

func TestTranscribeFormattingWhenLLMFailsDegraded(t *testing.T) {
	asrRaw := "明天是5月20日，顺便测试dark mode，再看看示例应用和新项目的题。"
	want := "明天是 5 月 20 日，顺便测试 dark mode，再看看 Demo 应用和新项目的题"

	h := newHarness(t, &fakeFile{text: asrRaw}, &fakeLLM{err: context.DeadlineExceeded}, func(c *Config, s *settings.Settings) {
		s.Features.Transcribe.Enhance = true
		s.Features.Transcribe.SetPunctuationMode(settings.PunctuationNoEnd)
		s.Features.Transcribe.SetSpacingMode(settings.SpacingAdd)
		c.Glossary = func(context.Context) ([]store.Term, error) {
			return []store.Term{
				{Term: "Demo", Aliases: []string{"示例"}, Enabled: true},
			}, nil
		}
	})

	id := h.start()
	h.speak(id, 4)
	end := h.rec.wait(t)
	if end.Result != want {
		t.Fatalf("degraded Result = %q, want %q", end.Result, want)
	}
}

func TestTranscribeRetryAppliesFormatting(t *testing.T) {
	tests := []struct {
		name    string
		enhance bool
		asrText string
		llmText string
		spacing string
		want    string
	}{
		{
			name:    "retry with llm cleanup",
			enhance: true,
			asrText: "明天是5月20日顺便测试dark mode",
			llmText: "明天是5月20日，顺便测试dark mode。",
			spacing: settings.SpacingAdd,
			want:    "明天是 5 月 20 日，顺便测试 dark mode",
		},
		{
			name:    "retry without llm cleanup",
			enhance: false,
			asrText: "明天是 5 月 20 日，顺便测试 dark mode？",
			spacing: settings.SpacingRemove,
			want:    "明天是5月20日，顺便测试dark mode",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var model LLM
			if tc.enhance {
				model = &fakeLLM{text: tc.llmText}
			}
			h := newHarness(t, &fakeFile{text: tc.asrText}, model, func(_ *Config, s *settings.Settings) {
				s.Features.Transcribe.Enhance = tc.enhance
				s.Features.Transcribe.SetPunctuationMode(settings.PunctuationNoEnd)
				s.Features.Transcribe.SetSpacingMode(tc.spacing)
			})
			pcm := make([]byte, asr.SampleRate*2)
			for i := 0; i < len(pcm); i += 2 {
				pcm[i+1] = byte(int8(40 * ((i/64)%2*2 - 1)))
			}
			if err := os.WriteFile(filepath.Join(h.hist.dir, "e1.wav"), asr.WAV(pcm, asr.SampleRate), 0o644); err != nil {
				t.Fatal(err)
			}
			e := store.Entry{
				ID: "e1", Kind: store.KindTranscribe, Status: store.StatusFailed,
				AppBundle: slack.BundleID, AppName: "Slack", Audio: "e1.wav",
				AudioUntil: time.Now().Add(time.Hour), AudioMS: 1000, CreatedAt: time.Now().Add(-time.Hour),
			}
			out, err := h.m.Retry(context.Background(), RetryRequest{Entry: e})
			if err != nil {
				t.Fatal(err)
			}
			if out.Result != tc.want {
				t.Fatalf("retry Result = %q, want %q", out.Result, tc.want)
			}
		})
	}
}

func TestTranscribeWholeSnippetSkipsFormatting(t *testing.T) {
	const snippetText = "用VoxtNew发送。"
	h := newHarness(t, &fakeFile{text: "my snippet"}, nil, func(c *Config, s *settings.Settings) {
		s.Features.Transcribe.Enhance = false
		s.Features.Transcribe.SetPunctuationMode(settings.PunctuationNoEnd)
		s.Features.Transcribe.SetSpacingMode(settings.SpacingAdd)
		c.Snippets = func(context.Context) ([]snippet.Snippet, error) {
			return []snippet.Snippet{{ID: "s1", Trigger: "my snippet", Text: snippetText}}, nil
		}
	})

	id := h.start()
	h.speak(id, 4)
	end := h.rec.wait(t)
	if end.Result != snippetText {
		t.Fatalf("whole snippet Result = %q, want untouched %q", end.Result, snippetText)
	}
}

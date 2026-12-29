package meeting

import (
	"context"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type speechInput func(context.Context, compose.Task) compose.Input

func (m *Manager) speechInput(ctx context.Context, task compose.Task) compose.Input {
	var prefs settings.Settings
	locale := "en"
	if m.cfg.SpeechSettings != nil {
		prefs, locale = m.cfg.SpeechSettings()
	}
	var tc TranscriptContext
	if m.cfg.Context != nil {
		tc = m.cfg.Context(ctx)
	}
	in := session.SpeechInput(prefs, locale, task, tc.Terms)
	if tc.Notes != "" {
		in.Dictionary = tc.Notes
	}
	return in
}

func (f speechInput) build(ctx context.Context, task compose.Task, text, target string) compose.Input {
	in := compose.Input{Task: task}
	if f != nil {
		in = f(ctx, task)
	}
	in.Text, in.TargetLanguage = text, target
	return in
}

func speechAnswer(ctx context.Context, chat TranslationChat, in compose.Input, batch bool) (string, bool) {
	out, err := compose.Build(in)
	if err != nil || ctx.Err() != nil {
		return "", false
	}
	if batch {
		out.System += "\n\nPreserve line breaks. Return exactly one line per input line in the same order, without numbering."
	}
	req := llm.Request{Thinking: &llm.Thinking{Mode: llm.ThinkOff}, Skill: llm.SkillTranslateText}
	if in.Task == compose.Transcribe {
		req.Skill = llm.SkillTranscribeEnhance
	}
	for _, m := range out.Messages() {
		req.Messages = append(req.Messages, llm.Message{Role: llm.Role(m.Role), Content: m.Content})
	}
	resp, err := chat.Chat(ctx, req)
	if err != nil || ctx.Err() != nil || resp.FinishReason == llm.FinishLength {
		return "", false
	}
	text := compose.Clean(resp.Text, in.Text)
	if in.Task == compose.Transcribe {
		text = compose.CleanOutput(resp.Text, in.Text, out.Custom())
	}
	return text, strings.TrimSpace(text) != ""
}

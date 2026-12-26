package session

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// SpeechInput supplies the same language, task and dictionary layers for
// dictation, spoken translation and live meeting fragments. Each caller
// supplies its own text, target and (for foreground sessions) app scene.
func SpeechInput(s settings.Settings, locale string, task compose.Task, terms []compose.Term) compose.Input {
	in := compose.Input{Task: task, MainLanguage: MainLanguage(s, locale), OtherLanguages: s.General.OtherLanguages, Glossary: terms, Dictionary: PromptDictionary(s)}
	switch task {
	case compose.Transcribe:
		f := s.Features.Transcribe
		in.TaskPrompt, in.Cleanup, in.Structure, in.PieceWords = f.Prompt, f.Cleanup, f.Structure, s.Tuning.Clean.PartWords
	case compose.Translate:
		f := s.Features.Translate
		in.TaskPrompt, in.Cleanup = f.Prompt, f.Cleanup
	}
	return in
}

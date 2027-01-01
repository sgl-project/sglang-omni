package meeting

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestCaptionSharesSpeechPromptsAndSwitch(t *testing.T) {
	var prefs settings.Settings
	prefs.Features.Transcribe.Prompt = "Correct only the transcription."
	prefs.Features.Translate.Prompt = "Translate into {{TARGET_LANGUAGE}}."
	m := NewManager(Config{SpeechSettings: func() (settings.Settings, string) { return prefs, "en" }})
	var calls []llm.Request
	chat := captionChat(func(_ context.Context, r llm.Request) (llm.Response, error) {
		calls = append(calls, r)
		if r.Skill == llm.SkillTranscribeEnhance {
			return llm.Response{Text: "Hello."}, nil
		}
		return llm.Response{Text: "你好。"}, nil
	})
	job := captionJob{text: "hello", input: m.speechInput, deadline: time.Now().Add(time.Second)}
	got, ok := job.render(t.Context(), chat)
	if !ok || got.Text != "Hello." || got.Translation != "" || len(calls) != 1 || !strings.Contains(calls[0].Messages[0].Content, prefs.Features.Transcribe.Prompt) {
		t.Fatalf("source only: %+v, calls %+v", got, calls)
	}
	job.target = "zh-Hans"
	got, ok = job.render(t.Context(), chat)
	if !ok || got.Text != "Hello." || got.Translation != "你好。" || len(calls) != 3 {
		t.Fatalf("translated: %+v, calls %+v", got, calls)
	}
	r := calls[2]
	if r.Skill != llm.SkillTranslateText || !strings.Contains(r.Messages[0].Content, "Translate into Simplified Chinese.") || !strings.Contains(r.Messages[len(r.Messages)-1].Content, "Hello.") {
		t.Fatalf("wrong translation request: %+v", r)
	}
}

func TestMeetingSwitchPublishesOneView(t *testing.T) {
	m := captionsManager(t)
	ctx := t.Context()
	id, err := m.Start(ctx, StartRequest{Mode: ModeMeeting})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Finish(ctx, id)
	stop := m.Subscribe(func(s Snapshot) {
		if s.Presenting != (s.Mode == ModeCaptions) {
			t.Errorf("mixed view: %s, band=%v", s.Mode, s.Presenting)
		}
	})
	defer stop()
	for _, target := range []string{"en", "", "ja"} {
		if err := m.SetTranslate(id, target, ""); err != nil {
			t.Fatal(err)
		}
		for _, mode := range []Mode{ModeCaptions, ModeMeeting} {
			if err := m.SetMode(ctx, id, mode); err != nil {
				t.Fatal(err)
			}
			if s := m.Current(); s.Mode != mode || s.Translate != target {
				t.Fatalf("mode %s target %q: %+v", mode, target, s)
			}
		}
	}
}

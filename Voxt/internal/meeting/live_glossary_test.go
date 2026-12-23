package meeting

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
)

func dictionaryOf(terms ...compose.Term) func(context.Context) TranscriptContext {
	return func(context.Context) TranscriptContext { return TranscriptContext{Terms: terms} }
}

// A recognizer wrote "S G lang" in a live meeting and the caption kept it:
// dictation's clean-up had the dictionary, the caption prompt did not.
func TestCaptionPromptCarriesTheDictionary(t *testing.T) {
	asked := make(chan llm.Request, 1)
	chat := captionChat(func(_ context.Context, req llm.Request) (llm.Response, error) {
		asked <- req
		return llm.Response{Text: `{"text":"We use SGLang.","translation":"我们用 SGLang。"}`}, nil
	})
	m := NewManager(Config{
		LLM:     func(context.Context, string) (SummaryChat, error) { return chat, nil },
		Context: dictionaryOf(compose.Term{Term: "SGLang", Aliases: []string{"S G lang"}}),
	})
	m.snap = Snapshot{ID: "test", Translate: "zh-Hans", Presenting: true}
	m.id, m.state = m.snap.ID, StateRecording
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	if err := m.startCaptions(ctx); err != nil {
		t.Fatal(err)
	}
	m.mu.Lock()
	m.queueCaption(Segment{ID: "1", Text: "we use S G lang"})
	m.mu.Unlock()
	select {
	case req := <-asked:
		system := req.Messages[0].Content
		if req.Messages[0].Role != llm.System || !strings.Contains(system, "- SGLang (heard as: S G lang)") {
			t.Fatalf("the caption prompt has no glossary:\n%s", system)
		}
		if req.Messages[1].Content != "we use S G lang" {
			t.Fatalf("the user message is %q, want the speech alone", req.Messages[1].Content)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("no caption was asked for")
	}
}

// Without a dictionary the caption prompt is the one it was.
func TestCaptionPromptWithoutADictionary(t *testing.T) {
	var system string
	chat := captionChat(func(_ context.Context, req llm.Request) (llm.Response, error) {
		system = req.Messages[0].Content
		return llm.Response{Text: `{"text":"Hi.","translation":"你好。"}`}, nil
	})
	job := captionJob{id: "1", text: "hi", target: "zh-Hans", deadline: time.Now().Add(time.Second)}
	if _, ok := job.render(t.Context(), chat); !ok || strings.Contains(system, "Glossary") {
		t.Fatalf("ok %v, prompt:\n%s", ok, system)
	}
}

// The live translation of an ordinary meeting gets the dictionary too, in
// a system message: the user message stays the lines to translate.
func TestLiveTranslationCarriesTheDictionary(t *testing.T) {
	asked := make(chan llm.Request, 1)
	chat := captionChat(func(_ context.Context, req llm.Request) (llm.Response, error) {
		asked <- req
		return llm.Response{Text: "我们用 SGLang。"}, nil
	})
	m := NewManager(Config{
		LLM:     func(context.Context, string) (SummaryChat, error) { return chat, nil },
		Context: dictionaryOf(compose.Term{Term: "SGLang"}),
	})
	m.initTranslator()
	m.translator.OnDone = func(uint64, int, string) {} // no meeting to write the line to
	m.translator.SetTarget("zh-Hans", "", chat)
	m.translator.Enqueue([]Segment{{StoreIdx: 1, Text: "We use SGLang."}})
	select {
	case req := <-asked:
		if len(req.Messages) != 2 || req.Messages[0].Role != llm.System || !strings.Contains(req.Messages[0].Content, "- SGLang") {
			t.Fatalf("the translation has no glossary: %+v", req.Messages)
		}
		if want := TranslateBatchPrompt("zh-Hans", []Segment{{Text: "We use SGLang."}}); req.Messages[1].Content != want {
			t.Fatalf("the user message is %q, want %q", req.Messages[1].Content, want)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("no translation was asked for")
	}
}

package voxtcore

import (
	"context"
	"errors"
	"net/http"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
)

func TestTranscribeCleansUpWithTheComposedPrompt(t *testing.T) {
	f, p := serveChat(t, "Let's meet at three tomorrow.")
	res, err := Process(context.Background(), ProcessRequest{
		Task: "transcribe", Text: "um let's meet at uh three tomorrow", MainLanguage: "en",
		Feature: Feature{Cleanup: true}, Terms: []Term{{Term: "Voxt", Aliases: []string{"vox"}}}, Provider: p,
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if res.Text != "Let's meet at three tomorrow." || res.Degraded {
		t.Fatalf("result = %+v", res)
	}
	if !strings.HasPrefix(res.Profile, "transcribe:cleanup") || res.PromptTokens != 10 || res.CompletionTokens != 3 {
		t.Fatalf("profile %q, tokens %d/%d", res.Profile, res.PromptTokens, res.CompletionTokens)
	}
	calls := f.calls()
	if len(calls) != 1 {
		t.Fatalf("%d requests, want 1", len(calls))
	}
	// The speech only in the user message, the glossary in the system
	// prompt (a small dictionary's), as on macOS (internal/compose).
	if c := calls[0]; !strings.Contains(c.user(), "<input>") || !strings.Contains(c.user(), "three tomorrow") ||
		strings.Contains(c.system(), "three tomorrow") || !strings.Contains(c.system(), "Voxt") || c.Model != "test-model" {
		t.Fatalf("request: system %q user %q model %q", c.system(), c.user(), c.Model)
	}
}

func TestTranscribeWithoutCleanupExpandsSnippetsWithoutTheModel(t *testing.T) {
	f, p := serveChat(t, "unused")
	list := []Snippet{{Trigger: "my email address", Text: "me@example.com"}}
	res, err := Process(context.Background(), ProcessRequest{
		Task: "transcribe", Text: "send it to my email address please", MainLanguage: "en", Snippets: list, Provider: p,
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(res.Text, "me@example.com") || strings.Contains(res.Text, "my email address") {
		t.Fatalf("text = %q", res.Text)
	}
	whole, err := Process(context.Background(), ProcessRequest{
		Task: "transcribe", Text: "My email address.", MainLanguage: "en", Feature: Feature{Cleanup: true}, Snippets: list, Provider: p,
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if whole.Text != "me@example.com" {
		t.Fatalf("a trigger alone = %q, want the snippet as saved", whole.Text)
	}
	if n := len(f.calls()); n != 0 {
		t.Fatalf("%d requests, want none", n)
	}
}

func TestTranscribeRestoresSnippetsAfterTheModel(t *testing.T) {
	list := []Snippet{{Trigger: "my email address", Text: "me@example.com"}}
	text := "send it to my email address"
	marked, said := snippet.Mark(text, snippets(list))
	if len(said) != 1 {
		t.Fatalf("Mark found %d triggers", len(said))
	}
	// The model keeps the marked trigger; the snippet replaces it after,
	// so the model never sees or rewrites the snippet's text.
	f, p := serveChat(t, "Send it to "+strings.TrimPrefix(marked, "send it to ")+".")
	res, err := Process(context.Background(), ProcessRequest{
		Task: "transcribe", Text: text, MainLanguage: "en", Feature: Feature{Cleanup: true}, Snippets: list, Provider: p,
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if res.Text != "Send it to me@example.com." {
		t.Fatalf("text = %q", res.Text)
	}
	if user := f.calls()[0].user(); !strings.Contains(user, marked) || strings.Contains(user, "me@example.com") {
		t.Fatalf("user message %q: want the marked trigger, not the snippet", user)
	}
}

func TestTranscribeKeepsTheSpeechWhenTheModelFails(t *testing.T) {
	f := &fakeChat{t: t, answers: []fakeAnswer{{status: http.StatusBadRequest}}}
	p := startChat(t, f)
	res, err := Process(context.Background(), ProcessRequest{
		Task: "transcribe", Text: "hello there", MainLanguage: "en", Feature: Feature{Cleanup: true}, Provider: p,
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if res.Text != "hello there" || !res.Degraded || res.Warning == "" {
		t.Fatalf("result = %+v", res)
	}
	// A setup that cannot be opened keeps the speech too, and says why.
	res, err = Process(context.Background(), ProcessRequest{
		Task: "transcribe", Text: "hello there", MainLanguage: "en", Feature: Feature{Cleanup: true}, Provider: Provider{Preset: "openai"},
	}, nil)
	if err != nil || res.Text != "hello there" || !res.Degraded || !strings.Contains(res.Warning, "API key") || res.WarningField != FieldKey {
		t.Fatalf("no key: %+v, %v", res, err)
	}
}

func TestTranscribeEmptyCleanupReturnsNoText(t *testing.T) {
	_, p := serveChat(t, "   ")
	_, err := Process(context.Background(), ProcessRequest{
		Task: "transcribe", Text: "um", MainLanguage: "en", Feature: Feature{Cleanup: true}, Provider: p,
	}, nil)
	if !errors.Is(err, ErrNoText) {
		t.Fatalf("err = %v, want ErrNoText", err)
	}
}

func TestDictionaryAliasesApplyDeterministically(t *testing.T) {
	glossary := []Term{{Term: "Voxt", Aliases: []string{"vox"}}}
	// Transcribe without cleanup still replaces aliases.
	res, err := Process(context.Background(), ProcessRequest{
		Task: "transcribe", Text: "hello vox", MainLanguage: "en", Terms: glossary, Provider: Provider{Preset: "custom"},
	}, nil)
	if err != nil || res.Text != "hello Voxt" {
		t.Fatalf("transcribe alias: %+v, %v", res, err)
	}
	// Translate replaces aliases on spoken speech, not typed text.
	f, p := serveChat(t, "你好 Voxt", "你好 vox")
	if _, err := Process(context.Background(), ProcessRequest{
		Task: "translate", Text: "hello vox", TargetLanguage: "zh-Hans", MainLanguage: "en", Terms: glossary, Provider: p,
	}, nil); err != nil {
		t.Fatal(err)
	}
	if _, err := Process(context.Background(), ProcessRequest{
		Task: "translate", Text: "hello vox", Typed: true, TargetLanguage: "zh-Hans", MainLanguage: "en", Terms: glossary, Provider: p,
	}, nil); err != nil {
		t.Fatal(err)
	}
	calls := f.calls()
	if !strings.Contains(calls[0].user(), "hello Voxt") || !strings.Contains(calls[1].user(), "hello vox") {
		t.Fatalf("spoken=%q typed=%q", calls[0].user(), calls[1].user())
	}
	// Rewrite replaces aliases in spoken instruction.
	f2, p2 := serveChat(t, "Rewritten.")
	if _, err := Process(context.Background(), ProcessRequest{
		Task: "rewrite", Text: "hi", Instruction: "mention vox", MainLanguage: "en", Terms: glossary, Provider: p2,
	}, nil); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(f2.calls()[0].user(), "mention Voxt") {
		t.Fatalf("rewrite instruction not aliased: %q", f2.calls()[0].user())
	}
}

func TestTranslateFlipsToMainLanguageWhenAlreadyInTarget(t *testing.T) {
	_, p := serveChat(t, "Hello world, this is English.")
	_, err := Process(context.Background(), ProcessRequest{
		Task: "translate", Text: "Hello world, this is English.", TargetLanguage: "en", MainLanguage: "zh", Typed: true, Provider: p,
	}, nil)
	if !errors.Is(err, ErrNotTranslated) {
		t.Fatalf("err = %v, want ErrNotTranslated when back-translation to zh-Hans echoes English", err)
	}
}

func TestTranslateFlipsSharedScriptFrenchIntoEnglish(t *testing.T) {
	f, p := serveChat(t, "Hello, I am late this morning.")
	res, err := Process(context.Background(), ProcessRequest{
		Task: "translate", Text: "Bonjour, je suis en retard ce matin.", TargetLanguage: "fr", MainLanguage: "en", Provider: p,
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if res.Text != "Hello, I am late this morning." || res.Retried {
		t.Fatalf("result = %+v", res)
	}
	if sys := f.calls()[0].system(); !strings.Contains(sys, "English") {
		t.Fatalf("prompt did not flip to English: %q", sys)
	}
}

func TestTranslateReturnsCancellationDuringStrictRetry(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	var n int
	fake := chatterFunc(func(ctx context.Context, req llm.Request) (llm.Response, error) {
		n++
		if n == 1 {
			return llm.Response{Text: "我们明天三点见。"}, nil
		}
		cancel()
		return llm.Response{}, context.Canceled
	})
	_, err := translate(ctx, fake, ProcessRequest{
		Task: "translate", Text: "我们明天三点见", TargetLanguage: "en", MainLanguage: "zh", Typed: true,
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
}

type chatterFunc func(ctx context.Context, req llm.Request) (llm.Response, error)

func (f chatterFunc) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	return f(ctx, req)
}

func TestTranslateAsksAgainStrictly(t *testing.T) {
	f, p := serveChat(t, "我们明天三点见。", "Let's meet at three tomorrow.")
	res, err := Process(context.Background(), ProcessRequest{
		Task: "translate", Text: "我们明天三点见", TargetLanguage: "en", MainLanguage: "zh", Feature: Feature{Cleanup: true}, Provider: p,
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if res.Text != "Let's meet at three tomorrow." || !res.Retried || res.PromptTokens != 20 {
		t.Fatalf("result = %+v", res)
	}
	calls := f.calls()
	if len(calls) != 2 || calls[0].system() == calls[1].system() {
		t.Fatalf("%d requests; the second must carry the strict layer", len(calls))
	}
}

func TestTranslateFailsWhenStillUntranslated(t *testing.T) {
	_, p := serveChat(t, "我们明天三点见。")
	_, err := Process(context.Background(), ProcessRequest{
		Task: "translate", Text: "我们明天三点见", TargetLanguage: "en", MainLanguage: "zh", Typed: true, Provider: p,
	}, nil)
	if !errors.Is(err, ErrNotTranslated) {
		t.Fatalf("err = %v, want ErrNotTranslated", err)
	}
}

func TestRewriteFromScratchAsksForATitledAnswer(t *testing.T) {
	f, p := serveChat(t, `{"title":"Leave request","content":"I would like to take Friday off."}`)
	res, err := Process(context.Background(), ProcessRequest{
		Task: "rewrite", Instruction: "write a short leave request for friday", MainLanguage: "en", Provider: p,
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if res.Title != "Leave request" || res.Text != "I would like to take Friday off." {
		t.Fatalf("result = %+v", res)
	}
	// The custom preset takes the schema in the prompt (llm.JSONPromptMode).
	if c := f.calls()[0]; !strings.Contains(c.system()+c.user(), `"title"`) {
		t.Fatalf("the request does not ask for the titled answer: system %q user %q", c.system(), c.user())
	}
}

// TestRewriteFromScratchReadsABrokenAnswer: the text of a titled answer
// whose JSON has a bare line break is read, not shown as JSON.
func TestRewriteFromScratchReadsABrokenAnswer(t *testing.T) {
	_, p := serveChat(t, "{\"title\":\"Leave request\",\"content\":\"Hello,\nI would like to take Friday off.\"}")
	res, err := Process(context.Background(), ProcessRequest{
		Task: "rewrite", Instruction: "write a short leave request for friday", MainLanguage: "en", Provider: p,
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if res.Title != "Leave request" || res.Text != "Hello,\nI would like to take Friday off." {
		t.Fatalf("result = %+v", res)
	}
}

func TestRewriteOfTextIsPlain(t *testing.T) {
	f, p := serveChat(t, "Could you send me the report by Friday?")
	res, err := Process(context.Background(), ProcessRequest{
		Task: "rewrite", Text: "send report friday", Instruction: "make it polite", MainLanguage: "en", Provider: p,
		Previous: nil,
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if res.Text != "Could you send me the report by Friday?" || res.Title != "" {
		t.Fatalf("result = %+v", res)
	}
	if c := f.calls()[0]; c.ResponseFormat != nil || !strings.Contains(c.user(), "make it polite") {
		t.Fatalf("request: format %v user %q", c.ResponseFormat, c.user())
	}
	// A follow-up sends the earlier turn before this one.
	if _, err := Process(context.Background(), ProcessRequest{
		Task: "rewrite", Instruction: "shorter", MainLanguage: "en", Provider: p,
		Previous: []Turn{{Instruction: "make it polite", Source: "send report friday", Answer: "Could you send me the report by Friday?"}},
	}, nil); err != nil {
		t.Fatal(err)
	}
	if c := f.calls()[1]; len(c.Messages) < 4 || c.ResponseFormat != nil {
		t.Fatalf("follow-up: %d messages, format %v", len(c.Messages), c.ResponseFormat)
	}
}

func TestProcessRefusesWhatItCannotDo(t *testing.T) {
	_, p := serveChat(t, "x")
	for name, req := range map[string]ProcessRequest{
		"unknown task":    {Task: "summarize", Text: "x", Provider: p},
		"no speech":       {Task: "transcribe", Text: "  ", Provider: p},
		"no translation":  {Task: "translate", Text: "", TargetLanguage: "en", Provider: p},
		"unknown preset":  {Task: "translate", Text: "x", TargetLanguage: "en", Provider: Provider{Preset: "nope"}},
		"sign-in service": {Task: "rewrite", Text: "x", Instruction: "y", Provider: Provider{Preset: "codex"}},
	} {
		if _, err := Process(context.Background(), req, nil); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

func TestFeaturePromptAppendsWithoutReplacingBuiltInRules(t *testing.T) {
	rule := "Write numbers as digits."
	// Translate keeps the target-language instruction and strict-retry layer.
	f, p := serveChat(t, "我们明天三点见。", "Let's meet at 3 tomorrow.")
	res, err := Process(context.Background(), ProcessRequest{
		Task: "translate", Text: "我们明天三点见", TargetLanguage: "en", MainLanguage: "zh",
		Feature: Feature{Cleanup: true, Prompt: rule}, Provider: p,
	}, nil)
	if err != nil || !res.Retried || res.Text != "Let's meet at 3 tomorrow." {
		t.Fatalf("translate with rules: %+v, %v", res, err)
	}
	calls := f.calls()
	if len(calls) != 2 {
		t.Fatalf("%d calls, want 2 (initial + strict retry)", len(calls))
	}
	for i, c := range calls {
		sys := c.system()
		if !strings.Contains(sys, rule) || (!strings.Contains(sys, "English") && !strings.Contains(sys, "英语")) {
			t.Fatalf("call %d missing rule or built-in target language: %q", i, sys)
		}
	}
	if calls[0].system() == calls[1].system() {
		t.Fatalf("strict retry did not add the strict layer when Feature.Prompt was set")
	}

	// Transcribe keeps built-in cleanup rules and appends the user's rule.
	f2, p2 := serveChat(t, "Meet at 3.")
	if _, err := Process(context.Background(), ProcessRequest{
		Task: "transcribe", Text: "meet at three", MainLanguage: "en",
		Feature: Feature{Cleanup: true, Prompt: rule}, Provider: p2,
	}, nil); err != nil {
		t.Fatal(err)
	}
	sys := f2.calls()[0].system()
	if !strings.Contains(sys, rule) || !strings.Contains(sys, "Additional rules:") {
		t.Fatalf("transcribe system prompt missing appended rule: %q", sys)
	}
}

func TestTruncatedResponsesAreHandledExplicitly(t *testing.T) {
	// Transcribe degrades to the recognised speech on FinishLength.
	f := &fakeChat{t: t, answers: []fakeAnswer{{text: "partial", finishReason: string(llm.FinishLength)}}}
	p := startChat(t, f)
	res, err := Process(context.Background(), ProcessRequest{
		Task: "transcribe", Text: "full recognised text", MainLanguage: "en",
		Feature: Feature{Cleanup: true}, Provider: p,
	}, nil)
	if err != nil {
		t.Fatalf("transcribe truncated: unexpected error %v", err)
	}
	if res.Text != "full recognised text" || !res.Degraded || !strings.Contains(res.Warning, "length limit") {
		t.Fatalf("transcribe truncated result = %+v", res)
	}

	// Translate and Rewrite return ErrTruncated on FinishLength.
	for _, req := range []ProcessRequest{
		{Task: "translate", Text: "你好", TargetLanguage: "en", MainLanguage: "zh", Typed: true, Provider: p},
		{Task: "rewrite", Text: "draft", Instruction: "polish", MainLanguage: "en", Provider: p},
	} {
		if _, err := Process(context.Background(), req, nil); !errors.Is(err, ErrTruncated) {
			t.Fatalf("%s truncated: err = %v, want ErrTruncated", req.Task, err)
		}
	}
}

func TestTranscribeBeforeAndSummaryContextKeepSystemPromptStatic(t *testing.T) {
	f, p := serveChat(
		t,
		"Second block polished.",
		"Third block polished.",
		"Clamped block polished.",
	)

	// Block 2: Before + SummaryContext are sent in user <before>, never in system.
	before2 := "First paragraph already cleaned up."
	summary2 := "Meeting notes about the Q4 iOS release timeline."
	res2, err := Process(context.Background(), ProcessRequest{
		Task:           "transcribe",
		Text:           "um second block raw speech",
		Before:         before2,
		SummaryContext: summary2,
		MainLanguage:   "en",
		Feature:        Feature{Cleanup: true},
		Provider:       p,
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if res2.Text != "Second block polished." {
		t.Fatalf("block 2 text = %q", res2.Text)
	}

	// Block 3: completely different Before & SummaryContext must keep System byte-identical
	// so provider prompt caching stays hot across a 1-2h session.
	before3 := "Second paragraph now finalized with different wording."
	summary3 := "Updated summary covering audio rotation and gap replay."
	if _, err := Process(context.Background(), ProcessRequest{
		Task:           "transcribe",
		Text:           "uh third block raw speech",
		Before:         before3,
		SummaryContext: summary3,
		MainLanguage:   "en",
		Feature:        Feature{Cleanup: true},
		Provider:       p,
	}, nil); err != nil {
		t.Fatal(err)
	}

	// Oversized Before (> 300 runes) must be clamped to <= 300 runes in <before>.
	longBefore := strings.Repeat("A", 450)
	if _, err := Process(context.Background(), ProcessRequest{
		Task:         "transcribe",
		Text:         "fourth block raw speech",
		Before:       longBefore,
		MainLanguage: "en",
		Feature:      Feature{Cleanup: true},
		Provider:     p,
	}, nil); err != nil {
		t.Fatal(err)
	}

	calls := f.calls()
	if len(calls) != 3 {
		t.Fatalf("got %d calls, want 3", len(calls))
	}
	c2, c3, c4 := calls[0], calls[1], calls[2]

	// Static system prompt check: contains <before> contract, NEVER contains dynamic text,
	// and is byte-for-byte identical between Block 2 and Block 3.
	if !strings.Contains(c2.system(), "<before>") {
		t.Fatalf("block 2 system prompt missing <before> contract: %q", c2.system())
	}
	if strings.Contains(c2.system(), before2) || strings.Contains(c2.system(), summary2) {
		t.Fatalf("dynamic before/summary leaked into system prompt: %q", c2.system())
	}
	if c2.system() != c3.system() {
		t.Fatalf("system prompt changed between blocks (breaks prompt cache)")
	}

	// User message check: contains <before> with summary + before, followed by <input>.
	u2 := c2.user()
	if !strings.Contains(u2, "<before>") || !strings.Contains(u2, before2) || !strings.Contains(u2, summary2) || !strings.Contains(u2, "<input>") {
		t.Fatalf("block 2 user message missing expected tags/context: %q", u2)
	}

	// Clamping check: <before> body for 450-'A' input must be <= 300 runes.
	u4 := c4.user()
	start := strings.Index(u4, "<before>")
	end := strings.Index(u4, "</before>")
	if start < 0 || end <= start {
		t.Fatalf("block 4 user message missing <before>...</before>: %q", u4)
	}
	beforeBody := strings.TrimSpace(u4[start+len("<before>") : end])
	if got := len([]rune(beforeBody)); got > 300 {
		t.Fatalf("clamped <before> length = %d runes, want <= 300", got)
	}
}

func TestTranscribeDeterministicFormattingPaths(t *testing.T) {
	// 1. Cleanup ON: LLM output gets spaced and trailing period omitted.
	_, p := serveChat(t, "今天是12月18日，想出来hang out的。")
	res, err := Process(context.Background(), ProcessRequest{
		Task: "transcribe", Text: "今天是12月18日想出来hang out的", MainLanguage: "zh",
		Feature:  Feature{Cleanup: true, OmitTrailingPeriod: true, ChineseSpacing: "latin_and_digits"},
		Provider: p,
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if res.Text != "今天是 12 月 18 日，想出来 hang out 的" {
		t.Fatalf("cleanup ON = %q", res.Text)
	}

	// 2. Cleanup OFF: raw text still gets deterministic formatting.
	res, err = Process(context.Background(), ProcessRequest{
		Task: "transcribe", Text: "今天是12月18日，想出来hang out的。", MainLanguage: "zh",
		Feature:  Feature{Cleanup: false, OmitTrailingPeriod: true, ChineseSpacing: "latin"},
		Provider: Provider{Preset: "custom"},
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if res.Text != "今天是12月18日，想出来 hang out 的" {
		t.Fatalf("cleanup OFF = %q", res.Text)
	}

	// 3. Degraded fallback (openErr != nil): still formats returned raw text.
	res, err = Process(context.Background(), ProcessRequest{
		Task: "transcribe", Text: "测试API效果。", MainLanguage: "zh",
		Feature:  Feature{Cleanup: true, OmitTrailingPeriod: true, ChineseSpacing: "latin"},
		Provider: Provider{Preset: "openai"},
	}, nil)
	if err != nil || !res.Degraded || res.Text != "测试 API 效果" {
		t.Fatalf("degraded = %+v, err = %v", res, err)
	}

	// 4. Whole-snippet trigger returns saved snippet verbatim (no formatting).
	res, err = Process(context.Background(), ProcessRequest{
		Task: "transcribe", Text: "官网地址", MainLanguage: "zh",
		Feature:  Feature{Cleanup: true, OmitTrailingPeriod: true, ChineseSpacing: "latin_and_digits"},
		Snippets: []Snippet{{Trigger: "官网地址", Text: "这是12月版。"}},
		Provider: Provider{Preset: "custom"},
	}, nil)
	if err != nil || res.Text != "这是12月版。" {
		t.Fatalf("whole snippet = %q, err = %v", res.Text, err)
	}

	// 5. Translate & Rewrite are completely unaffected.
	_, pt := serveChat(t, "今天是12月18日，想出来hang out的。")
	tres, err := Process(context.Background(), ProcessRequest{
		Task: "translate", Text: "Today is Dec 18.", TargetLanguage: "zh-Hans", MainLanguage: "en",
		Feature:  Feature{Cleanup: true, OmitTrailingPeriod: true, ChineseSpacing: "latin_and_digits"},
		Provider: pt,
	}, nil)
	if err != nil || tres.Text != "今天是12月18日，想出来hang out的。" {
		t.Fatalf("translate should be untouched: %q, err = %v", tres.Text, err)
	}

	_, pr := serveChat(t, "今天是12月18日，想出来hang out的。")
	rres, err := Process(context.Background(), ProcessRequest{
		Task: "rewrite", Text: "hi", Instruction: "rewrite", MainLanguage: "zh",
		Feature:  Feature{Cleanup: true, OmitTrailingPeriod: true, ChineseSpacing: "latin_and_digits"},
		Provider: pr,
	}, nil)
	if err != nil || rres.Text != "今天是12月18日，想出来hang out的。" {
		t.Fatalf("rewrite should be untouched: %q, err = %v", rres.Text, err)
	}

	// 6. Zero-value Feature{} is a strict no-op.
	zres, err := Process(context.Background(), ProcessRequest{
		Task: "transcribe", Text: "今天是12月18日，想出来hang out的。", MainLanguage: "zh",
		Feature:  Feature{},
		Provider: Provider{Preset: "custom"},
	}, nil)
	if err != nil || zres.Text != "今天是12月18日，想出来hang out的。" {
		t.Fatalf("zero-value Feature should be no-op: %q, err = %v", zres.Text, err)
	}
}

// The on-device rules (term check, restored case, growing parts) are
// runLocal's only: a remote provider's dictation keeps its own behaviour.
func TestRemoteTranscribeKeepsTheRemoteRules(t *testing.T) {
	// A term taken back with a cue the local check does not know: the answer stays.
	_, p := serveChat(t, "<output>用 Kafka</output>")
	res, err := Process(context.Background(), ProcessRequest{
		Task: "transcribe", Text: "用 Redis，改成 Kafka", MainLanguage: "zh", Feature: Feature{Cleanup: true},
		Terms: []Term{{Term: "Redis"}}, Provider: p,
	}, nil)
	if err != nil || res.Text != "用 Kafka" || res.Degraded {
		t.Errorf("term taken back: %+v, %v", res, err)
	}
	// The provider down: the speech is kept as recognised, its case untouched.
	f := &fakeChat{t: t, answers: []fakeAnswer{{status: http.StatusInternalServerError}}}
	res, err = Process(context.Background(), ProcessRequest{
		Task: "transcribe", Text: "我今天 get 到了这个点", MainLanguage: "zh", Feature: Feature{Cleanup: true}, Provider: startChat(t, f),
	}, nil)
	if err != nil || res.Text != "我今天 get 到了这个点" || !res.Degraded {
		t.Errorf("provider down: %+v, %v", res, err)
	}
	// A long dictation is asked in the parts its length gives, not in growing ones.
	f, p = serveChat(t, "<output>Done.</output>")
	text := strings.Repeat("we went over the plan and agreed to ship the first build next week. ", 29) // 406 words
	if _, err := Process(context.Background(), ProcessRequest{
		Task: "transcribe", Text: text, MainLanguage: "en", Feature: Feature{Cleanup: true}, Provider: p,
	}, nil); err != nil {
		t.Fatal(err)
	}
	if n := len(f.calls()); n != 2 {
		t.Fatalf("%d requests for %d words, want 2", n, len(strings.Fields(text)))
	}
}

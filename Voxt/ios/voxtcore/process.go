package voxtcore

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/dict"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
)

// Errors a step ends with, besides the language model's own (llm.Error).
var (
	ErrTask          = errors.New("voxtcore: unknown task")
	ErrNoText        = errors.New("voxtcore: nothing to process")
	ErrEmptyAnswer   = errors.New("the language model returned an empty answer")
	ErrNotTranslated = errors.New("the language model did not translate the text")
	ErrTruncated     = errors.New("the answer stopped at the language model's length limit")
)

// LLMTimeout bounds one attempt of a request (the macOS app's default
// write timeout).
const LLMTimeout = 60 * time.Second

// answerSchema is Rewrite's JSON answer (internal/session's).
var answerSchema = func() *llm.Schema {
	s := llm.Object(map[string]*llm.Schema{"title": llm.String(), "content": llm.String()}, "title", "content")
	s.Name = "answer"
	return s
}()

// chatter is what a step needs of llm.Client; tests count its calls.
type chatter interface {
	Chat(ctx context.Context, req llm.Request) (llm.Response, error)
}

// Process runs req's language-model step over client (nil:
// http.DefaultClient).
func Process(ctx context.Context, req ProcessRequest, client *http.Client) (ProcessResult, error) {
	backend, err := openLLM(req.Provider, client)
	if err != nil && req.Task != string(compose.Transcribe) {
		return ProcessResult{}, err
	}
	start := time.Now()
	var res ProcessResult
	switch compose.Task(req.Task) {
	case compose.Transcribe:
		res, err = transcribe(ctx, backend, err, req)
	case compose.Translate:
		res, err = translate(ctx, backend, req)
	case compose.Rewrite:
		res, err = rewrite(ctx, backend, req)
	default:
		return ProcessResult{}, fmt.Errorf("%w: %q", ErrTask, req.Task)
	}
	res.LatencyMillis = time.Since(start).Milliseconds()
	return res, err
}

// openLLM is the client of p with retries and timeouts.
func openLLM(p Provider, client *http.Client) (chatter, error) {
	backend, err := openBackend(p, client)
	if err != nil {
		return nil, err
	}
	// As providers.Open: a second attempt when the first fails in a way
	// worth retrying (a timeout, a 5xx, a dropped connection).
	return &llm.Client{Backend: backend, Timeout: LLMTimeout, Retry: llm.RetryPolicy{MaxAttempts: 2}}, nil
}

func baseInput(req ProcessRequest) compose.Input {
	return compose.Input{
		MainLanguage: req.MainLanguage, OtherLanguages: req.OtherLanguages,
		Dictionary: req.Notes, Glossary: terms(req.Terms),
	}
}

// appendRules appends the user's additive rules ("Your rules" in the iOS UI)
// to the composed system prompt without replacing Voxt's built-in task
// instructions, target-language rules, or strict-retry layer.
// appendNaturalStructureGuidance appends a cache-stable natural-flow and
// length-adaptive paragraphing layer when Structure is enabled for Transcribe,
// so output is immediately ready to send while preserving the speaker's voice.
func appendNaturalStructureGuidance(out compose.Output, structure bool) compose.Output {
	if !structure {
		return out
	}
	guidance := `Natural flow and paragraphing:
- Shape the text the way the speaker would type it so it is ready to send as-is: keep their voice, perspective, and natural warmth while trimming verbal clutter and tightening loose spoken phrasing into clean, slightly polished prose—never stiff or robotic.
- Adapt structure to length: keep short 1-2 sentence messages as a single tight paragraph (never over-split or add bullets); when the speaker moves across distinct thoughts, transitions, or points, insert blank lines between short readable paragraphs (typically 1-3 sentences each).
- Use lists sparingly: keep conversational transitions ("first... second... also...") as natural paragraphs; use numbered ("1. 2. 3.") or "-" lists only for genuine enumerations of concrete items, checklists, or sequential steps.
- Never add unasked headings, summaries, or bold formatting.`
	if out.Language == compose.Chinese {
		guidance = `自然成文与分段：
- 按说话人自己亲手打字时的样子组织，做到生成即可直接发送：保留说话人的个人语气、看法和自然表达，去掉多余的口语填充和松散衔接，让句子干净流畅、略微正式但不僵硬、不带套话。
- 篇幅自适应：一两句简短的话保持为单个紧凑段落，绝不强行拆行或加列表；包含多个意思、观点推进或话题转换时，用空行（双换行）自然分成简短易读的段落（每段通常 1～3 句），让文字有呼吸感。
- 谨慎使用列表：对话式的承接（如“首先……其次……另外……最后……”）优先用空行分段，保持自然段落感；只有明确列举多项具体事项、清单或操作步骤时，才用“1. 2. 3.”或“- ”列表。
- 不添加未说过的标题、总结或加粗格式，保留中英文之间空格。`
	}
	out.System = strings.TrimSpace(out.System) + "\n\n" + guidance
	return out
}

func appendRules(out compose.Output, rules string) compose.Output {
	rules = strings.TrimSpace(rules)
	if rules == "" {
		return out
	}
	heading := "Additional rules:"
	if out.Language == compose.Chinese {
		heading = "附加规则："
	}
	out.System = strings.TrimSpace(out.System) + "\n\n" + heading + "\n" + rules
	return out
}

// transcribe cleans up the speech in parts, as internal/session's
// cleanParts does: a part the model fails on stays as recognised. A
// backend that could not be opened (openErr) keeps all of it so.
func transcribe(ctx context.Context, backend chatter, openErr error, req ProcessRequest) (ProcessResult, error) {
	text := strings.TrimSpace(req.Text)
	if text == "" {
		return ProcessResult{}, ErrNoText
	}
	if len(req.Terms) > 0 {
		text = dict.Replace(text, dictTerms(req.Terms))
	}
	list := snippets(req.Snippets)
	if s, ok := snippet.Whole(text, list); ok { // only a trigger: the snippet as saved
		return ProcessResult{Text: snippet.Alone(s.Text)}, nil
	}
	if !req.Feature.Cleanup {
		return ProcessResult{Text: expandSnippets(text, text, list)}, nil
	}
	if openErr != nil {
		var field string
		var ce *Error
		if errors.As(openErr, &ce) {
			field = ce.Field
		}
		return ProcessResult{Text: expandSnippets(text, text, list), Degraded: true, Warning: openErr.Error(), WarningField: field}, nil
	}
	in := baseInput(req)
	if isPredominantlyChinese(text) && compose.TemplateSet(in.MainLanguage) != compose.Chinese {
		if prev := strings.TrimSpace(in.MainLanguage); prev != "" {
			in.OtherLanguages = append(append([]string(nil), in.OtherLanguages...), prev)
		}
		in.MainLanguage = "zh"
	}
	marked, said := snippet.Mark(text, list)
	in.Task, in.Cleanup, in.Structure, in.Text, in.Snippets = compose.Transcribe, true, req.Feature.Structure, marked, len(said) > 0
	parts, err := compose.BuildParts(in)
	if err != nil {
		return ProcessResult{}, err
	}
	res := ProcessResult{Profile: parts[0].Profile()}
	answers := make([]string, 0, len(parts))
	for i, p := range parts {
		out := appendRules(appendNaturalStructureGuidance(p.Output, req.Feature.Structure), req.Feature.Prompt)
		resp, err := backend.Chat(ctx, llm.Request{
			Messages: messages(out), Skill: llm.SkillTranscribeEnhance, InputChars: utf8.RuneCountInString(text),
		})
		if ctx.Err() != nil {
			return ProcessResult{}, ctx.Err()
		}
		if err == nil && resp.FinishReason == llm.FinishLength {
			err = ErrTruncated
		}
		if err != nil {
			if !res.Degraded {
				res.Degraded, res.Warning = true, fmt.Sprintf("piece %d of %d kept as recognised: %v", i+1, len(parts), err)
			}
			answers = append(answers, p.Text) // marked: expandSnippets restores it
			continue
		}
		res.PromptTokens += resp.Usage.PromptTokens
		res.CompletionTokens += resp.Usage.CompletionTokens
		answers = append(answers, compose.CleanOutput(resp.Text, p.Text, p.Custom()))
	}
	res.Text = expandSnippets(text, compose.JoinParts(parts, answers), list)
	if strings.TrimSpace(res.Text) == "" {
		return ProcessResult{}, ErrNoText
	}
	return res, nil
}

// expandSnippets replaces the triggers said in text with their snippets
// in result, after the model (internal/session's expandSnippets).
func expandSnippets(text, result string, list []snippet.Snippet) string {
	_, said := snippet.Mark(text, list)
	if len(said) == 0 {
		return result
	}
	return snippet.Restore(result, said, said)
}

// translate asks once and, when the answer looks untranslated, once
// more, strictly (internal/session's write).
func translate(ctx context.Context, backend chatter, req ProcessRequest) (ProcessResult, error) {
	in := baseInput(req)
	in.Text = strings.TrimSpace(req.Text)
	if in.Text == "" {
		return ProcessResult{}, ErrNoText
	}
	if req.Typed {
		in.Selected = true
	} else {
		if len(req.Terms) > 0 {
			in.Text = dict.Replace(in.Text, dictTerms(req.Terms))
		}
		in.Cleanup = req.Feature.Cleanup
	}
	in.Task, in.TargetLanguage, in.BackLanguage = compose.Translate, compose.TranslateInto(req.TargetLanguage, req.MainLanguage, in.Text), req.MainLanguage
	answer, res, err := ask(ctx, backend, in, req.Feature.Prompt)
	if err != nil {
		return res, err
	}
	if compose.Untranslated(in.Text, answer.Content, in.TargetLanguage) && ctx.Err() == nil {
		in.Strict = true
		again, strict, err := ask(ctx, backend, in, req.Feature.Prompt)
		if err != nil {
			if ctx.Err() != nil {
				return res, ctx.Err()
			}
		} else {
			strict.PromptTokens += res.PromptTokens
			strict.CompletionTokens += res.CompletionTokens
			answer, res = again, strict
		}
		res.Retried = true
		if compose.Untranslated(in.Text, answer.Content, in.TargetLanguage) && compose.LanguageMismatch(in.Text, in.TargetLanguage) {
			return res, ErrNotTranslated
		}
	}
	if answer.Content == "" {
		return res, ErrEmptyAnswer
	}
	res.Text = answer.Content
	return res, nil
}

// rewrite rewrites the text by the instruction, or writes from scratch
// with a title (an answer card's).
func rewrite(ctx context.Context, backend chatter, req ProcessRequest) (ProcessResult, error) {
	in := baseInput(req)
	instruction := strings.TrimSpace(req.Instruction)
	if len(req.Terms) > 0 && instruction != "" {
		instruction = dict.Replace(instruction, dictTerms(req.Terms))
	}
	in.Task, in.Cleanup, in.Instruction, in.Text = compose.Rewrite, req.Feature.Cleanup, instruction, req.Text
	for _, t := range req.Previous {
		in.Previous = append(in.Previous, compose.Turn{Instruction: t.Instruction, Selection: t.Source, Answer: compose.Answer{Title: t.Title, Content: t.Answer}})
	}
	in.Answer = strings.TrimSpace(in.Text) == "" && len(in.Previous) == 0
	answer, res, err := ask(ctx, backend, in, req.Feature.Prompt)
	if err != nil {
		return res, err
	}
	if answer.Content == "" {
		return res, ErrEmptyAnswer
	}
	res.Text, res.Title = answer.Content, answer.Title
	return res, nil
}

// ask sends one Translate or Rewrite request and cleans its answer
// (internal/session's ask, without the streaming).
func ask(ctx context.Context, backend chatter, in compose.Input, rules string) (compose.Answer, ProcessResult, error) {
	out, err := compose.Build(in)
	if err != nil {
		return compose.Answer{}, ProcessResult{}, err
	}
	out = appendRules(out, rules)
	skill := llm.SkillTranslateText
	if in.Task == compose.Rewrite {
		skill = llm.SkillRewrite
	}
	req := llm.Request{Messages: messages(out), Skill: skill, InputChars: utf8.RuneCountInString(in.Text + in.Typed + in.Instruction)}
	if in.Answer {
		req.Format, req.Schema = llm.FormatJSON, answerSchema
	}
	res := ProcessResult{Profile: out.Profile()}
	resp, err := backend.Chat(ctx, req)
	if err != nil {
		return compose.Answer{}, res, err
	}
	res.PromptTokens, res.CompletionTokens = resp.Usage.PromptTokens, resp.Usage.CompletionTokens
	if resp.FinishReason == llm.FinishLength {
		return compose.Answer{}, res, ErrTruncated
	}
	inputs := []string{in.Text + "\n" + in.Typed + "\n" + in.Instruction}
	for _, turn := range in.Previous {
		inputs = append(inputs, turn.Instruction+"\n"+turn.Selection+"\n"+turn.Typed+"\n"+turn.Answer.Title+"\n"+turn.Answer.Content)
	}
	quote := cmp.Or(in.Text, in.Instruction)
	switch {
	case in.Answer:
		if a, ok := compose.ParseAnswer(resp.Text, inputs...); ok {
			return a, res, nil
		}
		text := strings.TrimSpace(strings.Trim(strings.TrimSpace(resp.Text), "`"))
		return compose.Answer{Content: compose.CleanRewrite(text, inputs, false, quote)}, res, nil
	case in.Task == compose.Rewrite:
		return compose.Answer{Content: compose.CleanRewrite(resp.Text, inputs, false, quote)}, res, nil
	default:
		return compose.Answer{Content: compose.CleanWithInputs(resp.Text, inputs, quote)}, res, nil
	}
}

func messages(out compose.Output) []llm.Message {
	msgs := make([]llm.Message, 0, len(out.History)+2)
	for _, m := range out.Messages() {
		msgs = append(msgs, llm.Message{Role: llm.Role(m.Role), Content: m.Content})
	}
	return msgs
}

// isPredominantlyChinese reports whether dictated text is mainly Chinese (Han
// characters without Japanese Kana), so bilingual users on an English-locale
// phone still get Voxt's full Chinese cleanup & structure prompt rules.
func isPredominantlyChinese(s string) bool {
	var han, letters int
	for _, r := range s {
		if unicode.In(r, unicode.Hiragana, unicode.Katakana) {
			return false
		}
		if unicode.In(r, unicode.Han) {
			han++
			letters++
		} else if unicode.IsLetter(r) {
			letters++
		}
	}
	return han >= 4 && han*10 >= letters*3
}

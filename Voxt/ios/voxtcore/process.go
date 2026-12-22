package voxtcore

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"net/http"
	"regexp"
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
		res, err = transcribe(ctx, backend, err, req, false)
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
// backend that could not be opened (openErr) keeps all of it so. local
// (the on-device 4B, runLocal) adds its own rules: English speech under
// Chinese rules, growing parts, the term check and the restored case.
func transcribe(ctx context.Context, backend chatter, openErr error, req ProcessRequest, local bool) (ProcessResult, error) {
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
	// The rules go in the speech's language: under the Chinese rules the local 4B wrote English speech in Chinese.
	speech := ""
	if chinese := compose.TemplateSet(in.MainLanguage) == compose.Chinese; isPredominantlyChinese(text) && !chinese {
		speech = "zh"
	} else if local && chinese && isLatinOnly(text) {
		speech = "en"
	}
	if speech != "" {
		if prev := strings.TrimSpace(in.MainLanguage); prev != "" {
			in.OtherLanguages = append(append([]string(nil), in.OtherLanguages...), prev)
		}
		in.MainLanguage = speech
	}
	marked, said := snippet.Mark(text, list)
	in.Task, in.Cleanup, in.Structure, in.Text, in.Snippets = compose.Transcribe, true, req.Feature.Structure, marked, len(said) > 0
	build := compose.BuildParts
	if local {
		build = compose.GrowingParts // the app asks again as a recording grows (LocalEngines.earlyParts)
	}
	parts, err := build(in)
	if err != nil {
		return ProcessResult{}, err
	}
	if len(parts) == 0 {
		return ProcessResult{Text: expandSnippets(text, text, list)}, nil
	}
	res := ProcessResult{Profile: parts[0].Profile()}
	answers := make([]string, 0, len(parts))
	for i, p := range parts {
		out := appendRules(p.Output, req.Feature.Prompt)
		if local {
			out.System = localZhRules.Replace(out.System)
		}
		resp, err := backend.Chat(ctx, llm.Request{
			Messages: messages(out), Skill: llm.SkillTranscribeEnhance, InputChars: utf8.RuneCountInString(text),
		})
		if ctx.Err() != nil {
			return ProcessResult{}, ctx.Err()
		}
		if err == nil && resp.FinishReason == llm.FinishLength {
			err = ErrTruncated
		}
		cleaned := ""
		if err == nil {
			res.PromptTokens += resp.Usage.PromptTokens
			res.CompletionTokens += resp.Usage.CompletionTokens
			cleaned = compose.CleanOutput(resp.Text, p.Text, p.Custom())
			if local {
				cleaned, err = keptTerms(p.Text, cleaned, req.Terms)
			}
		}
		if err != nil {
			if !res.Degraded {
				res.Degraded, res.Warning = true, fmt.Sprintf("piece %d of %d kept as recognised: %v", i+1, len(parts), err)
			}
			raw := p.Text // marked: expandSnippets restores it
			if local {
				raw = rawCase(raw, req.Terms, isPredominantlyChinese(text))
			}
			answers = append(answers, raw)
			continue
		}
		answers = append(answers, cleaned)
	}
	res.Text = expandSnippets(text, compose.JoinParts(parts, answers), list)
	if strings.TrimSpace(res.Text) == "" {
		return ProcessResult{}, ErrNoText
	}
	return res, nil
}

// caseWords are written so in a part of Chinese speech, cleaned or kept as
// recognised: the recogniser writes "ios的api" and the 4B copies it.
var caseWords = []string{"API", "URL", "PR", "iOS"}

// rawCase is a part kept as recognised with the case of the user's terms
// restored, and of caseWords and HTTP verbs in Chinese speech.
func rawCase(text string, list []Term, chinese bool) string {
	words := make([]string, 0, len(list)+len(caseWords))
	for _, t := range list {
		if !commonWord(t.Term, text, chinese) {
			words = append(words, t.Term)
		}
	}
	if chinese {
		words = append(words, caseWords...)
		text = httpVerbs(text)
	}
	return dict.FixCase(text, words)
}

// httpVerb is an HTTP verb with the words around it that make it one.
var httpVerb = regexp.MustCompile(`(?i)(改成|换成)?\s*\b(get|post|put|patch|delete)\b(\s*(?:请求|接口|方法|调用))?`)

// listOpener ends the text before a verb that starts a list; 没用 and 有用 are other words ("没用get，post请求再说").
var listOpener = regexp.MustCompile(`^$|(?:^|[^没有])用$|支持$`)

// httpVerbs writes in capitals an HTTP verb in Chinese speech said as one:
// a request word after it ("用get请求") or 改成 or 换成 before it. The other
// verbs that stand bare in the same clause get capitals too ("get和post请求"),
// as do the items of a list that ends in that clause ("get、post、put请求"),
// and so does a bare verb set against it with 不是, or 是 opening its clause,
// in the same sentence ("不是put，改成post"). Elsewhere, or with Chinese right
// after them, the words are loan words ("我get了", "发了个post", "delete掉",
// "我没get，然后改成post", "我还是get，用post请求").
func httpVerbs(text string) string {
	ms := httpVerb.FindAllStringSubmatchIndex(text, -1)
	// a verb's clause; a list item followed only by a separator and the next verb is in the next verb's clause.
	// A comma also ends a clause ("我没get，post请求也不行"), so it joins only after a verb that opens its clause or follows a listOpener.
	in := make([]int, len(ms))
	for i := len(ms) - 1; i >= 0; i-- {
		in[i] = breakBefore(text, ms[i][4], clauseEnds)
		if i+1 < len(ms) {
			sep := strings.TrimSpace(text[ms[i][5]:ms[i+1][4]])
			before := strings.TrimSpace(text[in[i]:ms[i][4]])
			listed := listOpener.MatchString(before)
			if sep == "、" || (sep == "，" || sep == ",") && listed {
				in[i] = in[i+1]
			}
		}
	}
	clause, sentence := map[int]bool{}, map[int]bool{} // a verb in it is said as one
	for i, m := range ms {
		if m[2] >= 0 || m[6] >= 0 {
			clause[in[i]] = true
			sentence[breakBefore(text, m[4], sentenceEnds)] = true
		}
	}
	b := []byte(text)
	for i, m := range ms {
		before := strings.TrimSpace(text[breakBefore(text, m[4], clauseEnds):m[4]])
		contrast := before == "是" || strings.HasSuffix(before, "不是")
		if m[2] >= 0 || m[6] >= 0 || bare(text[m[5]:]) &&
			(clause[in[i]] || contrast && sentence[breakBefore(text, m[4], sentenceEnds)]) {
			copy(b[m[4]:m[5]], strings.ToUpper(text[m[4]:m[5]]))
		}
	}
	return string(b)
}

const (
	sentenceEnds = "。？！.?!\n"
	clauseEnds   = sentenceEnds + "，、；,;"
)

// breakBefore is where the sentence or clause (by its ends) holding byte i starts.
func breakBefore(text string, i int, ends string) int {
	return strings.LastIndexAny(text[:i], ends) + 1
}

// bare reports a verb followed by no Chinese word, or by 和 or 或 in a list.
func bare(rest string) bool {
	r, _ := utf8.DecodeRuneInString(strings.TrimLeft(rest, " "))
	return !unicode.Is(unicode.Han, r) || r == '和' || r == '或'
}

// takenBack is a correction cue: a term the speaker takes back may go.
var takenBack = regexp.MustCompile(`不对|不是|错了|等等|说错|我是说|(?i)\b(?:wait|no|oh no|I mean|actually|sorry)\b`)

// keptTerms is a cleaned part with the user's terms written as in the
// dictionary (F2, QUAL-01), or an error naming a term the part says and
// the answer left out (translated, respelled or dropped): the part is
// then kept as recognised. A term with a correction cue in the 50 bytes
// after it may go. Chinese speech also gets the case of caseWords and of
// HTTP verbs said as one.
func keptTerms(part, answer string, list []Term) (string, error) {
	words := make([]string, 0, len(list))
	for _, t := range list {
		word := commonWord(t.Term, part, isPredominantlyChinese(part))
		if i := dict.Index(part, t.Term); i >= 0 && !word && dict.Index(answer, t.Term) < 0 && !takenBack.MatchString(part[i:min(len(part), i+len(t.Term)+50)]) {
			return "", fmt.Errorf("refused: term dropped: %s", t.Term)
		}
		if !word {
			words = append(words, t.Term)
		}
	}
	if isPredominantlyChinese(part) {
		words = append(words, caseWords...)
		answer = httpVerbs(answer)
	}
	return dict.FixCase(answer, words), nil
}

// commonWord reports an all-capitals term that English speech says only in
// lower case: it is the common word ("how should I put it"), so its drop is
// not checked and its case is not restored.
func commonWord(term, text string, chinese bool) bool {
	return !chinese && strings.ToUpper(term) == term && strings.ToLower(term) != term && !strings.Contains(text, term)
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

// isLatinOnly reports whether every letter of s is Latin (at least one).
func isLatinOnly(s string) bool {
	n := 0
	for _, r := range s {
		if unicode.IsLetter(r) {
			if !unicode.Is(unicode.Latin, r) {
				return false
			}
			n++
		}
	}
	return n > 0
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

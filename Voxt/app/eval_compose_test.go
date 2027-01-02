package main

// Shared Desktop + iOS compose evaluation loop (Evaluation-Loop-Driven Development).
//
// Offline contract test (runs in every `go test` CI run):
//
//	go test -run TestComposeEvalSuiteLoadsAndBuildsPrompts -v .
//
// Live LLM evaluation (runs every case in testdata/eval/compose_cases.json against
// the real shared `internal/compose` prompts via OpenAI / Qwen / DeepSeek / SiliconFlow / etc.):
//
//	VOXT_EVAL_COMPOSE=1 go test -count=1 -timeout 10m -run TestEvalCompose -v .
//
// Multi-turn streaming strategy comparison (Full-Context vs Chained Incremental):
//
//	VOXT_EVAL_MULTITURN=1 go test -count=1 -timeout 10m -run TestEvalMultiTurnStrategies -v .
//
// Optional environment variables:
//   - VOXT_EVAL_PRESET=openai|dashscope|deepseek|gemini|anthropic|custom|... (default: auto-detect)
//   - VOXT_EVAL_BASE_URL=https://api.example.com/v1 (custom OpenAI-compatible endpoint)
//   - VOXT_EVAL_API_KEY=... (explicit ephemeral key; never logged)
//   - VOXT_EVAL_MODEL=... (override preset default model)
//   - VOXT_EVAL_ONLY=mt-zh-narrative-arc,... (comma-separated case IDs)
//   - VOXT_EVAL_PREDICTION=1 (enable OpenAI Predicted Outputs A/B test on transcribe cases)
import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/eval"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/secrets"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestComposeEvalSuiteLoadsAndBuildsPrompts(t *testing.T) {
	set, err := eval.LoadPolish(filepath.Join("testdata", "eval"))
	if err != nil {
		t.Fatalf("LoadPolish: %v", err)
	}
	glossary := make([]compose.Term, 0, len(set.Dictionary))
	for _, term := range set.Dictionary {
		glossary = append(glossary, compose.Term{Term: term})
	}
	for _, c := range set.Cases {
		in := compose.Input{
			Task:           compose.Task(c.Task),
			Cleanup:        true,
			Structure:      c.Structure,
			MainLanguage:   c.Lang,
			TargetLanguage: c.TargetLang,
			Glossary:       glossary,
			Text:           c.Input,
		}
		if c.Lang == "zh" {
			in.OtherLanguages = []string{"en"}
		} else {
			in.OtherLanguages = []string{"zh"}
		}
		out, err := compose.Build(in)
		if err != nil {
			t.Fatalf("compose.Build(%s): %v", c.ID, err)
		}
		if strings.TrimSpace(out.System) == "" || strings.TrimSpace(out.User) == "" {
			t.Fatalf("compose.Build(%s): empty system or user prompt", c.ID)
		}
	}
}

func resolveEvalProvider() (settings.Provider, string, error) {
	want := strings.TrimSpace(os.Getenv("VOXT_EVAL_PRESET"))
	model := strings.TrimSpace(os.Getenv("VOXT_EVAL_MODEL"))
	baseURL := strings.TrimSpace(os.Getenv("VOXT_EVAL_BASE_URL"))
	explicitKey := strings.TrimSpace(os.Getenv("VOXT_EVAL_API_KEY"))

	if baseURL != "" {
		id := want
		if id == "" {
			id = "custom"
		}
		if explicitKey == "" {
			return settings.Provider{}, "", fmt.Errorf("VOXT_EVAL_BASE_URL set without VOXT_EVAL_API_KEY")
		}
		return settings.Provider{ID: id, Endpoint: baseURL, Model: model}, explicitKey, nil
	}
	if want != "" && explicitKey != "" {
		return settings.Provider{ID: want, Model: model}, explicitKey, nil
	}

	tryPreset := func(id, envKey string) (settings.Provider, string, bool) {
		if want != "" && want != id {
			return settings.Provider{}, "", false
		}
		if envKey != "" {
			if k := strings.TrimSpace(os.Getenv(envKey)); k != "" {
				return settings.Provider{ID: id, Model: model}, k, true
			}
		}
		if k, err := secrets.Key(providers.Account(local.LLM, id), "").Get(); err == nil && strings.TrimSpace(k) != "" {
			return settings.Provider{ID: id, Model: model}, strings.TrimSpace(k), true
		}
		return settings.Provider{}, "", false
	}

	candidates := [][2]string{
		{"openai", "OPENAI_API_KEY"},
		{"dashscope", "DASHSCOPE_API_KEY"},
		{"deepseek", "DEEPSEEK_API_KEY"},
		{"gemini", "GEMINI_API_KEY"},
		{"anthropic", "ANTHROPIC_API_KEY"},
		{"openrouter", "OPENROUTER_API_KEY"},
	}
	for _, c := range candidates {
		if p, k, ok := tryPreset(c[0], c[1]); ok {
			return p, k, nil
		}
	}
	return settings.Provider{}, "", fmt.Errorf("no LLM API key found in env or VoxtNew Keychain (checked preset=%q)", want)
}

func TestEvalCompose(t *testing.T) {
	if os.Getenv("VOXT_EVAL_COMPOSE") != "1" {
		t.Skip("set VOXT_EVAL_COMPOSE=1 to run live compose evaluation against a real LLM")
	}
	prov, key, err := resolveEvalProvider()
	if err != nil {
		t.Fatalf("resolveEvalProvider: %v", err)
	}
	backend, err := providers.NewLLM(prov, key, nil)
	if err != nil {
		t.Fatalf("NewLLM: %v", err)
	}
	client := &llm.Client{Backend: backend}
	set, err := eval.LoadPolish(filepath.Join("testdata", "eval"))
	if err != nil {
		t.Fatalf("LoadPolish: %v", err)
	}

	onlyRaw := strings.TrimSpace(os.Getenv("VOXT_EVAL_ONLY"))
	var only []string
	if onlyRaw != "" {
		only = strings.Split(onlyRaw, ",")
	}
	glossary := make([]compose.Term, 0, len(set.Dictionary))
	for _, term := range set.Dictionary {
		glossary = append(glossary, compose.Term{Term: term})
	}

	tb := &table{head: []string{"case", "set", "ok", "para", "list", "ms", "ratio", "faults"}}
	var passed, total int
	var times []time.Duration

	var punct eval.Punct
	var words eval.Score
	scored := 0
	for _, c := range set.Cases {
		if len(only) > 0 && !slices.Contains(only, c.ID) {
			continue
		}
		total++
		in := compose.Input{
			Task:           compose.Task(c.Task),
			Cleanup:        true,
			Structure:      c.Structure,
			MainLanguage:   c.Lang,
			TargetLanguage: c.TargetLang,
			Glossary:       glossary,
			Text:           c.Input,
		}
		if c.Lang == "zh" {
			in.OtherLanguages = []string{"en"}
		} else {
			in.OtherLanguages = []string{"zh"}
		}
		built, err := compose.Build(in)
		if err != nil {
			t.Fatalf("compose.Build(%s): %v", c.ID, err)
		}
		msgs := make([]llm.Message, 0, 2+len(built.History))
		msgs = append(msgs, llm.Message{Role: llm.System, Content: built.System})
		for _, h := range built.History {
			role := llm.User
			if h.Role == "assistant" {
				role = llm.Assistant
			}
			msgs = append(msgs, llm.Message{Role: role, Content: h.Content})
		}
		msgs = append(msgs, llm.Message{Role: llm.User, Content: built.User})

		var firstToken time.Duration
		start := time.Now()
		req := llm.Request{
			Messages:   msgs,
			Thinking:   &llm.Thinking{Mode: llm.ThinkOff},
			InputChars: len([]rune(c.Input)),
			OnDelta: func(string) {
				if firstToken == 0 {
					firstToken = time.Since(start)
				}
			},
		}
		if os.Getenv("VOXT_EVAL_PREDICTION") == "1" && c.Task == "transcribe" {
			req.Prediction = "<output>\n" + c.Input + "\n</output>"
		}

		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		resp, err := client.Chat(ctx, req)
		lat := time.Since(start)
		cancel()
		if err != nil {
			tb.add(c.ID, c.Set, "ERR", "-", "-", lat.Milliseconds(), "-", err.Error())
			continue
		}
		times = append(times, lat)
		out := compose.CleanOutput(resp.Text, c.Input, false)
		v := eval.CheckPolish(c, out, "")
		if c.Clean != "" {
			scored++
			punct = punct.Add(eval.ComparePunct(c.Clean, out))
			words = words.Add(eval.Compare(c.Clean, out))
		}
		okStr := "FAIL"
		if v.OK() {
			passed++
			okStr = "PASS"
		}
		tb.add(c.ID, c.Set, okStr, v.Paragraphs, v.ListItems, lat.Milliseconds(), fmt.Sprintf("%.2f", v.CompressionRatio), v.Faults())
		if !v.OK() || os.Getenv("VOXT_EVAL_VERBOSE") == "1" {
			tag := "PASS"
			if !v.OK() {
				tag = "FAIL"
			}
			t.Logf("\n--- %s %s (%s) [%dms] ---\nIN : %s\nOUT: %s\n", tag, c.ID, v.Faults(), lat.Milliseconds(), c.Input, out)
		}
	}

	sort.Slice(times, func(i, j int) bool { return times[i] < times[j] })
	var p50, p95 int64
	if len(times) > 0 {
		p50 = times[len(times)/2].Milliseconds()
		p95 = times[min(len(times)-1, (len(times)*95)/100)].Milliseconds()
	}
	if scored > 0 {
		t.Logf("Punctuation (%d cases): precision %.0f%%, recall %.0f%%, same kind %.0f%% | %d words changed of %d",
			scored, 100*punct.Precision(), 100*punct.Recall(), 100*punct.Kind(), words.Edits(), words.N)
	}
	t.Logf("\nCompose Eval Summary (preset=%s model=%s prediction=%s): %d/%d passed (%.1f%%) | p50=%dms p95=%dms\n%s",
		prov.ID, prov.Model, os.Getenv("VOXT_EVAL_PREDICTION"), passed, total, float64(passed)*100/float64(max(total, 1)), p50, p95, tb.String())
}

// buildComposeMessages constructs the standard llm.Message slice from compose.Build.
func buildComposeMessages(c eval.PolishCase, glossary []compose.Term, text string) (compose.Output, []llm.Message, error) {
	in := compose.Input{
		Task:           compose.Task(c.Task),
		Cleanup:        true,
		Structure:      c.Structure,
		MainLanguage:   c.Lang,
		TargetLanguage: c.TargetLang,
		Glossary:       glossary,
		Text:           text,
	}
	if c.Lang == "zh" {
		in.OtherLanguages = []string{"en"}
	} else {
		in.OtherLanguages = []string{"zh"}
	}
	built, err := compose.Build(in)
	if err != nil {
		return compose.Output{}, nil, err
	}
	msgs := make([]llm.Message, 0, 2+len(built.History))
	msgs = append(msgs, llm.Message{Role: llm.System, Content: built.System})
	for _, h := range built.History {
		role := llm.User
		if h.Role == "assistant" {
			role = llm.Assistant
		}
		msgs = append(msgs, llm.Message{Role: role, Content: h.Content})
	}
	msgs = append(msgs, llm.Message{Role: llm.User, Content: built.User})
	return built, msgs, nil
}

// evalHasRetractionCue mirrors KeyboardDirectPipeline.hasRetractionCue (Build 61).
func evalHasRetractionCue(tail string) bool {
	lower := strings.ToLower(tail)
	for _, cue := range []string{
		"不对", "不是", "全删", "重写", "重来", "算了还是", "刚才说错", "前面那个",
		"scratch that", "never mind", "actually no",
	} {
		if strings.Contains(lower, cue) {
			return true
		}
	}
	return false
}

// evalRunChainedIncremental replicates Build 61's KeyboardSpeculativeCleaner +
// maybeProcessTailLLM turn-by-turn so we can measure quality regressions and
// stop-to-result latency objectively against full-context compose.
func evalRunChainedIncremental(
	client *llm.Client,
	c eval.PolishCase,
	glossary []compose.Term,
) (finalOut string, stopLatency time.Duration, calls int, err error) {
	const continuationHint = "\n\nContinuation mode: <previous_context> has ALREADY been cleaned and written before this segment. Do NOT repeat <previous_context>. Clean ONLY the new speech inside <input>...</input> so it continues naturally (matching tone, punctuation, and paragraphing) and put ONLY the cleaned continuation inside <output>...</output>."

	var settledCleaned string
	var settledRaw string
	for i, turn := range c.Turns {
		isLast := i == len(c.Turns)-1
		if settledCleaned == "" {
			_, msgs, berr := buildComposeMessages(c, glossary, turn)
			if berr != nil {
				return "", 0, calls, berr
			}
			t0 := time.Now()
			ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
			resp, cerr := client.Chat(ctx, llm.Request{
				Messages:   msgs,
				Thinking:   &llm.Thinking{Mode: llm.ThinkOff},
				InputChars: len([]rune(turn)),
			})
			lat := time.Since(t0)
			cancel()
			calls++
			if cerr != nil {
				return "", lat, calls, cerr
			}
			settledRaw = turn
			settledCleaned = compose.CleanOutput(resp.Text, turn, false)
			if isLast {
				stopLatency = lat
			}
			continue
		}

		// Mirror Build 61's retraction cue gate: mid-speech skips advancing settled
		// prefix; on the final turn it falls back to full-context cleanup.
		if evalHasRetractionCue(turn) {
			if isLast {
				_, msgs, berr := buildComposeMessages(c, glossary, c.Input)
				if berr != nil {
					return "", 0, calls, berr
				}
				t0 := time.Now()
				ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
				resp, cerr := client.Chat(ctx, llm.Request{
					Messages:   msgs,
					Thinking:   &llm.Thinking{Mode: llm.ThinkOff},
					InputChars: len([]rune(c.Input)),
				})
				lat := time.Since(t0)
				cancel()
				calls++
				if cerr != nil {
					return "", lat, calls, cerr
				}
				return compose.CleanOutput(resp.Text, c.Input, false), lat, calls, nil
			}
			continue
		}

		// Mirror maybeProcessTailLLM: pass last 140 runes of cleanedPrefix as <previous_context>.
		built, _, berr := buildComposeMessages(c, glossary, turn)
		if berr != nil {
			return "", 0, calls, berr
		}
		prefixRunes := []rune(settledCleaned)
		if len(prefixRunes) > 140 {
			prefixRunes = prefixRunes[len(prefixRunes)-140:]
		}
		userContent := fmt.Sprintf("<previous_context>\n%s\n</previous_context>\n<input>\n%s\n</input>", string(prefixRunes), turn)
		msgs := []llm.Message{
			{Role: llm.System, Content: built.System + continuationHint},
			{Role: llm.User, Content: userContent},
		}
		t0 := time.Now()
		ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
		resp, cerr := client.Chat(ctx, llm.Request{
			Messages:   msgs,
			Thinking:   &llm.Thinking{Mode: llm.ThinkOff},
			InputChars: len([]rune(turn)),
		})
		lat := time.Since(t0)
		cancel()
		calls++
		if cerr != nil {
			return "", lat, calls, cerr
		}
		tailOut := compose.CleanOutput(resp.Text, turn, false)
		settledRaw = eval.JoinTurns([]string{settledRaw, turn})
		settledCleaned = eval.JoinTurns([]string{settledCleaned, tailOut})
		if isLast {
			stopLatency = lat
		}
	}
	return settledCleaned, stopLatency, calls, nil
}

// splitAtLastSentenceEnd splits raw into (completePrefix, incompleteTail) at the
// last terminal sentence punctuation so we never send a half-finished clause to the LLM.
func splitAtLastSentenceEnd(raw string) (complete, pending string) {
	runes := []rune(strings.TrimSpace(raw))
	lastEnd := -1
	for i, r := range runes {
		switch r {
		case '。', '！', '？', '!', '?':
			lastEnd = i
		case '.':
			// Avoid splitting decimal numbers like "1.5" or "v2.0"
			if i == len(runes)-1 || runes[i+1] == ' ' || runes[i+1] == '\n' {
				lastEnd = i
			}
		}
	}
	if lastEnd < 0 {
		return "", string(runes)
	}
	return strings.TrimSpace(string(runes[:lastEnd+1])), strings.TrimSpace(string(runes[lastEnd+1:]))
}

// extractTagContent extracts the body of <tag>...</tag>, preserving leading newlines
// when preserveLeadingNewlines is true (critical for paragraph/list <append> markers).
func extractTagContent(text, tag string, preserveLeadingNewlines bool) (string, bool) {
	openTag := "<" + tag + ">"
	closeTag := "</" + tag + ">"
	start := strings.Index(text, openTag)
	if start < 0 {
		return "", false
	}
	rest := text[start+len(openTag):]
	if end := strings.Index(rest, closeTag); end >= 0 {
		rest = rest[:end]
	}
	if !preserveLeadingNewlines {
		return strings.TrimSpace(rest), true
	}
	// Strip the single formatting newline immediately after <append>\n if present,
	// while preserving intentional paragraph (\n\n) or list (\n) breaks.
	if strings.HasPrefix(rest, "\r\n") {
		rest = rest[2:]
	} else if strings.HasPrefix(rest, "\n") {
		rest = rest[1:]
	}
	rest = strings.TrimRight(rest, " \t\r\n")
	return rest, true
}

// joinSmartAppend joins settledCleaned and appendDelta while honoring explicit
// paragraph (\n\n) or list-line (\n) breaks returned inside <append>.
func joinSmartAppend(settled, delta string) string {
	a := strings.TrimRight(settled, " \t\r\n")
	if a == "" {
		return strings.TrimSpace(delta)
	}
	if strings.TrimSpace(delta) == "" {
		return a
	}
	leadingNewlines := 0
	for _, r := range delta {
		if r == '\n' {
			leadingNewlines++
		} else if r == '\r' {
			continue
		} else {
			break
		}
	}
	b := strings.TrimSpace(delta)
	if leadingNewlines >= 2 {
		return a + "\n\n" + b
	}
	if leadingNewlines == 1 {
		return a + "\n" + b
	}
	// If b itself starts with a markdown list item, always place it on a new line.
	if eval.CountListItems(b) > 0 && (strings.HasPrefix(b, "- ") || strings.HasPrefix(b, "* ") || (len(b) >= 3 && b[0] >= '0' && b[0] <= '9' && (b[1] == '.' || b[1] == ')'))) {
		return a + "\n" + b
	}
	return eval.JoinTurns([]string{a, b})
}

// evalRunSmartIncremental implements the model-directed semantic incremental protocol
// (<append>, <append_paragraph>, <append_line>, <replace>) with sentence-boundary
// buffering (never commits mid-clause fragments). Works identically across Qwen,
// DeepSeek, Doubao, Gemini, Anthropic, and OpenAI.
func evalRunSmartIncremental(
	client *llm.Client,
	c eval.PolishCase,
	glossary []compose.Term,
) (finalOut string, stopLatency time.Duration, calls int, mode string, err error) {
	const zhProtocol = `

增量续写协议（严格遵守）：
用户消息中 <already_cleaned> 是前文已经整理好的文本，<input> 是说话者紧接着新说的内容。
先判断 <input> 与前文的关系，只选择以下四个标签之一输出（标签外不写任何内容）：
1. <append>...</append>（同段续写）：<input> 紧接前文同一话题继续说明，只需把 <input> 的整理结果放进标签内（绝不重复 <already_cleaned>）。
2. <append_paragraph>...</append_paragraph>（另起新段）：<input> 开启了新话题、明显转折或结论收尾（如“但更有意思的是、另外、对了、所以结论很明确、最后”等），需要空一行分段；只把 <input> 的整理结果放进标签内（绝不重复 <already_cleaned>）。
3. <append_line>...</append_line>（续写列表下一行）：<already_cleaned> 已经以列表项结尾，且 <input> 是下一条列表项（延续 2. / 3. 或 - ）；只把新列表项放进标签内。
4. <replace>...</replace>（回改全文）：仅当 <input> 取消/否定/推翻/对调了前文内容（如改时间、改人名、推翻方案）、修正了前文同音错字、前文末尾被误加了句号截断了半句话需要与 <input> 连成通顺一句，或前文原本是散文但加上 <input> 后整体构成了 3 项以上的编号/无序列表（如“第一点/第二点/第三点”或“一个是/还有就是/另外”）需要把前文一起重排成列表时，把前文与新内容合并重整后的**完整最终文本**放进标签内。`

	const enProtocol = `

Incremental protocol (strictly follow):
<already_cleaned> contains the already-cleaned prefix; <input> contains the speaker's newly spoken continuation.
Choose EXACTLY ONE output tag (nothing outside the tags):
1. <append>...</append> (same paragraph): <input> continues the same paragraph without altering <already_cleaned>. Output ONLY the cleaned continuation (NEVER repeat <already_cleaned>).
2. <append_paragraph>...</append_paragraph> (new paragraph): <input> starts a new topic, pivot, or conclusion needing a blank-line paragraph break. Output ONLY the cleaned new paragraph.
3. <append_line>...</append_line> (next list item): <already_cleaned> ends with a list item and <input> is the next list item. Output ONLY the cleaned next list item.
4. <replace>...</replace> (retroactive rewrite): ONLY when <input> cancels, retracts, contradicts, swaps details, fixes an earlier homophone, or turns an earlier prose prefix into a unified multi-item list, output the COMPLETE revised text covering both <already_cleaned> and <input>.`

	protocol := zhProtocol
	if c.Lang == "en" {
		protocol = enProtocol
	}

	var settledCleaned string
	var pendingRaw string
	lastMode := "full"

	for i, turn := range c.Turns {
		isLast := i == len(c.Turns)-1
		if pendingRaw == "" {
			pendingRaw = strings.TrimSpace(turn)
		} else {
			pendingRaw = eval.JoinTurns([]string{pendingRaw, turn})
		}

		var chunk string
		if isLast {
			chunk = strings.TrimSpace(pendingRaw)
			pendingRaw = ""
		} else {
			complete, rem := splitAtLastSentenceEnd(pendingRaw)
			if len([]rune(complete)) < 20 {
				// Buffer incomplete mid-clause fragments until a sentence finishes.
				continue
			}
			chunk = complete
			pendingRaw = rem
		}
		if chunk == "" {
			continue
		}

		if settledCleaned == "" {
			_, msgs, berr := buildComposeMessages(c, glossary, chunk)
			if berr != nil {
				return "", 0, calls, lastMode, berr
			}
			t0 := time.Now()
			ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
			resp, cerr := client.Chat(ctx, llm.Request{
				Messages:   msgs,
				Thinking:   &llm.Thinking{Mode: llm.ThinkOff},
				InputChars: len([]rune(chunk)),
			})
			lat := time.Since(t0)
			cancel()
			calls++
			if cerr != nil {
				return "", lat, calls, lastMode, cerr
			}
			settledCleaned = compose.CleanOutput(resp.Text, chunk, false)
			lastMode = "full"
			if isLast {
				stopLatency = lat
			}
			continue
		}

		built, _, berr := buildComposeMessages(c, glossary, chunk)
		if berr != nil {
			return "", 0, calls, lastMode, berr
		}
		userContent := fmt.Sprintf("<already_cleaned>\n%s\n</already_cleaned>\n<input>\n%s\n</input>", settledCleaned, chunk)
		msgs := []llm.Message{
			{Role: llm.System, Content: built.System + protocol},
			{Role: llm.User, Content: userContent},
		}
		t0 := time.Now()
		ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
		resp, cerr := client.Chat(ctx, llm.Request{
			Messages:   msgs,
			Thinking:   &llm.Thinking{Mode: llm.ThinkOff},
			InputChars: len([]rune(chunk)),
		})
		lat := time.Since(t0)
		cancel()
		calls++
		if cerr != nil {
			return "", lat, calls, lastMode, cerr
		}

		if rep, ok := extractTagContent(resp.Text, "replace", false); ok && rep != "" {
			settledCleaned = rep
			lastMode = "replace"
		} else if para, ok := extractTagContent(resp.Text, "append_paragraph", false); ok && para != "" {
			settledCleaned = strings.TrimRight(settledCleaned, " \t\r\n") + "\n\n" + para
			lastMode = "append_para"
		} else if line, ok := extractTagContent(resp.Text, "append_line", false); ok && line != "" {
			settledCleaned = strings.TrimRight(settledCleaned, " \t\r\n") + "\n" + line
			lastMode = "append_line"
		} else if app, ok := extractTagContent(resp.Text, "append", true); ok {
			settledCleaned = joinSmartAppend(settledCleaned, app)
			lastMode = "append"
		} else {
			// Graceful fallback if model returned <output> instead of semantic tags.
			fallback := compose.CleanOutput(resp.Text, chunk, false)
			settledCleaned = joinSmartAppend(settledCleaned, fallback)
			lastMode = "fallback"
		}
		if isLast {
			stopLatency = lat
		}
	}
	return settledCleaned, stopLatency, calls, lastMode, nil
}

func TestEvalMultiTurnStrategies(t *testing.T) {
	if os.Getenv("VOXT_EVAL_MULTITURN") != "1" {
		t.Skip("set VOXT_EVAL_MULTITURN=1 to compare full-context vs incremental cleanup on multi-turn cases")
	}
	prov, key, err := resolveEvalProvider()
	if err != nil {
		t.Fatalf("resolveEvalProvider: %v", err)
	}
	backend, err := providers.NewLLM(prov, key, nil)
	if err != nil {
		t.Fatalf("NewLLM: %v", err)
	}
	client := &llm.Client{Backend: backend}
	set, err := eval.LoadPolish(filepath.Join("testdata", "eval"))
	if err != nil {
		t.Fatalf("LoadPolish: %v", err)
	}
	onlyRaw := strings.TrimSpace(os.Getenv("VOXT_EVAL_ONLY"))
	var only []string
	if onlyRaw != "" {
		only = strings.Split(onlyRaw, ",")
	}
	glossary := make([]compose.Term, 0, len(set.Dictionary))
	for _, term := range set.Dictionary {
		glossary = append(glossary, compose.Term{Term: term})
	}

	skipLegacy := os.Getenv("VOXT_EVAL_SKIP_LEGACY_INC") == "1"
	tb := &table{head: []string{"case", "full", "full_ms", "smart", "smart_ms", "mode", "calls", "smart_faults"}}
	var total, fullPass, smartPass int
	var fullTimes, smartTimes []time.Duration
	var legacyPass int
	var legacyTimes []time.Duration

	for _, c := range set.Cases {
		if len(c.Turns) < 2 {
			continue
		}
		if len(only) > 0 && !slices.Contains(only, c.ID) {
			continue
		}
		total++

		// Strategy A: Full-context baseline at Stop
		_, msgs, err := buildComposeMessages(c, glossary, c.Input)
		if err != nil {
			t.Fatalf("buildComposeMessages(%s): %v", c.ID, err)
		}
		t0 := time.Now()
		ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
		fullResp, fullErr := client.Chat(ctx, llm.Request{
			Messages:   msgs,
			Thinking:   &llm.Thinking{Mode: llm.ThinkOff},
			InputChars: len([]rune(c.Input)),
		})
		fullLat := time.Since(t0)
		cancel()

		var fullOut string
		fullStatus := "ERR"
		fullFaults := ""
		if fullErr != nil {
			fullFaults = fullErr.Error()
		} else {
			fullTimes = append(fullTimes, fullLat)
			fullOut = compose.CleanOutput(fullResp.Text, c.Input, false)
			fullV := eval.CheckPolish(c, fullOut, "")
			if fullV.OK() {
				fullPass++
				fullStatus = "PASS"
			} else {
				fullStatus = "FAIL"
				fullFaults = fullV.Faults()
			}
		}

		// Optional Strategy B: Legacy Build 61 Chained Incremental
		if !skipLegacy {
			incOut, incStopLat, _, incErr := evalRunChainedIncremental(client, c, glossary)
			if incErr == nil {
				legacyTimes = append(legacyTimes, incStopLat)
				if eval.CheckPolish(c, incOut, "").OK() {
					legacyPass++
				}
			}
		}

		// Strategy C: Smart Incremental (<append>/<replace> + sentence-boundary buffering)
		smartOut, smartStopLat, smartCalls, smartMode, smartErr := evalRunSmartIncremental(client, c, glossary)
		smartStatus := "ERR"
		smartFaults := ""
		if smartErr != nil {
			smartFaults = smartErr.Error()
		} else {
			smartTimes = append(smartTimes, smartStopLat)
			smartV := eval.CheckPolish(c, smartOut, "")
			if smartV.OK() {
				smartPass++
				smartStatus = "PASS"
			} else {
				smartStatus = "FAIL"
				smartFaults = smartV.Faults()
			}
		}

		tb.add(c.ID, fullStatus, fullLat.Milliseconds(), smartStatus, smartStopLat.Milliseconds(), smartMode, smartCalls, smartFaults)
		if fullStatus != "PASS" || smartStatus != "PASS" {
			t.Logf("\n=== %s ===\nFULL (%s, %dms, %s):\n%s\n\nSMART_INC (%s, stop=%dms, mode=%s, calls=%d, %s):\n%s\n",
				c.ID, fullStatus, fullLat.Milliseconds(), fullFaults, fullOut,
				smartStatus, smartStopLat.Milliseconds(), smartMode, smartCalls, smartFaults, smartOut)
		}
	}

	percentile := func(d []time.Duration, p int) int64 {
		if len(d) == 0 {
			return 0
		}
		cp := append([]time.Duration(nil), d...)
		sort.Slice(cp, func(i, j int) bool { return cp[i] < cp[j] })
		return cp[min(len(cp)-1, (len(cp)*p)/100)].Milliseconds()
	}

	extra := ""
	if !skipLegacy {
		extra = fmt.Sprintf("\n  LEGACY_INC  : %d/%d (%.1f%%) | stop p50=%dms p95=%dms",
			legacyPass, total, float64(legacyPass)*100/float64(max(total, 1)), percentile(legacyTimes, 50), percentile(legacyTimes, 95))
	}
	t.Logf("\nMulti-Turn Eval Summary (preset=%s model=%s):\n  FULL        : %d/%d (%.1f%%) | stop p50=%dms p95=%dms%s\n  SMART_INC   : %d/%d (%.1f%%) | stop p50=%dms p95=%dms\n%s",
		prov.ID, prov.Model,
		fullPass, total, float64(fullPass)*100/float64(max(total, 1)), percentile(fullTimes, 50), percentile(fullTimes, 95),
		extra,
		smartPass, total, float64(smartPass)*100/float64(max(total, 1)), percentile(smartTimes, 50), percentile(smartTimes, 95),
		tb.String())
}

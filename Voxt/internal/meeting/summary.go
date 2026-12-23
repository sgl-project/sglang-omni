package meeting

import (
	"context"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

const (
	VarTranscriptRecord = "{{TRANSCRIPT_RECORD}}"
	// VarSummaryChars is the summary's length limit in characters, set by
	// how long the meeting ran (SummaryChars).
	VarSummaryChars    = "{{SUMMARY_CHARS}}"
	summaryWindowWords = 3000 // a summary window's most words (compose.Words), when the whole meeting does not fit
	wholeMeeting       = 1 << 30
)

// DefaultSummaryPrompt is the built-in meeting summary template.
const DefaultSummaryPrompt = `Your task is to generate a clear, credible, and concise transcript summary based on the provided transcript and return one valid JSON object. Please strictly follow the requirements below:

User's main language:
{{USER_MAIN_LANGUAGE}}

Transcript:
` + VarTranscriptRecord + `

When generating the summary, please adhere to the following specifications:
1. Regardless of the language used in the transcript, the final summary must be output in the user's main language.
2. The main body of the summary should be within {{SUMMARY_CHARS}} characters (for Chinese) or maintain equivalent conciseness (for non-Chinese languages), prioritizing efficiency over mere character count.
3. Prioritize extracting the following content:
   - Context and background
   - Key discussion points and notable viewpoints
   - Decisions reached or clear conclusions
   - Risks, blockers, and unresolved issues
   - Follow-up items that still need attention
4. Put the key points, decisions reached, and major risks/blockers as concise items in the "takeaways" array inside "transcript_summary".
5. If there are explicit or strongly implied to-do tasks in the transcript, include them in the "todo_list" field of the JSON.
6. Strictly base on the content of the transcript; do not fabricate any unmentioned facts. If information is insufficient, use conservative expressions. When a speaker corrects themselves ("ten, no, twenty"), take what they said last: a self-correction is not a disagreement.
7. The title should be brief and accurately summarize the transcript theme.
8. Translation rules:
   - Non-user-main-language content in the transcript must be translated into the user's main language.
   - Proper nouns, product names, URLs, and code snippets can be kept in their original form.
9. The summary field and takeaway items are plain text only. Do not use markdown, bullets, tables, code fences, or HTML. If paragraph breaks are needed inside the JSON string, use normal JSON newline escapes. Do not double-escape line breaks.

The output must be JSON only, with no surrounding markdown or explanation, and must conform exactly to this JSON Schema:
{
  "type": "object",
  "additionalProperties": false,
  "required": ["transcript_summary", "todo_list"],
  "properties": {
    "transcript_summary": {
      "type": "object",
      "additionalProperties": false,
      "required": ["title", "summary", "takeaways"],
      "properties": {
        "title": {
          "type": "string",
          "minLength": 1,
          "maxLength": 80,
          "description": "Brief transcript theme"
        },
        "summary": {
          "type": "string",
          "minLength": 1,
          "description": "Plain-text summary covering context, key discussion flow, and outcome. Use JSON newline escapes only when paragraph breaks improve readability."
        },
        "takeaways": {
          "type": "array",
          "items": {
            "type": "string",
            "minLength": 1,
            "description": "One concise key point, decision reached, or risk/blocker"
          }
        }
      }
    },
    "todo_list": {
      "type": "array",
      "items": {
        "type": "string",
        "minLength": 1,
        "description": "One task with owner and deadline when mentioned"
      }
    }
  }
}

Note: If there are no takeaways or to-do tasks, use empty arrays. Ensure the JSON is properly formatted, with no trailing commas, and the content accurately reflects the transcript in fluent, natural language conforming to the user's main language expression habits.`

// Summary is a generated meeting summary.
type Summary struct {
	Title       string
	Body        string
	Takeaways   []string `json:"takeaways,omitempty"`
	Todos       []string
	GeneratedAt time.Time
}

// EncodeJSON stores a summary on the meetings table.
func (s Summary) EncodeJSON() (string, error) {
	var doc struct {
		Title       string   `json:"title"`
		Body        string   `json:"body"`
		Takeaways   []string `json:"takeaways,omitempty"`
		Todos       []string `json:"todos"`
		GeneratedAt int64    `json:"generated_at"`
	}
	doc.Title = s.Title
	doc.Body = s.Body
	doc.Takeaways = s.Takeaways
	doc.Todos = s.Todos
	if s.GeneratedAt.IsZero() {
		doc.GeneratedAt = time.Now().UnixMilli()
	} else {
		doc.GeneratedAt = s.GeneratedAt.UnixMilli()
	}
	b, err := json.Marshal(doc)
	return string(b), err
}

// ParseStoredSummary decodes the meetings.summary column.
func ParseStoredSummary(raw string) (Summary, bool) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return Summary{}, false
	}
	var doc struct {
		Title       string   `json:"title"`
		Body        string   `json:"body"`
		Takeaways   []string `json:"takeaways,omitempty"`
		Todos       []string `json:"todos"`
		GeneratedAt int64    `json:"generated_at"`
	}
	if json.Unmarshal([]byte(raw), &doc) != nil {
		return Summary{}, false
	}
	s := Summary{Title: doc.Title, Body: doc.Body, Takeaways: doc.Takeaways, Todos: doc.Todos}
	if doc.GeneratedAt > 0 {
		s.GeneratedAt = time.UnixMilli(doc.GeneratedAt)
	}
	return s, true
}

// SpeakerLabel is how a segment speaker appears in transcripts and exports.
func SpeakerLabel(speaker string, names map[string]string) string {
	if speaker == "me" {
		return "Me"
	}
	if n := strings.TrimSpace(names[speaker]); n != "" {
		return n
	}
	switch speaker {
	case "":
		return "Them"
	default:
		if n, ok := strings.CutPrefix(speaker, "s"); ok {
			if _, err := strconv.Atoi(n); err == nil {
				return "Speaker " + n
			}
		}
		return speaker
	}
}

// TranscriptRecord formats segments for summary prompts (Voxt 1.x llmInputText).
func TranscriptRecord(segs []Segment, names map[string]string) string {
	lines := make([]string, 0, len(segs))
	for _, seg := range segs {
		text := strings.TrimSpace(seg.Text)
		if text == "" {
			continue
		}
		lines = append(lines, fmt.Sprintf("%s：%s", SpeakerLabel(seg.Speaker, names), text))
	}
	return strings.TrimSpace(strings.Join(lines, "\n"))
}

// SummaryChars is the summary's length limit for a meeting that ran
// length: 1200 characters per 20 minutes, from 1200 to 3600. Offline, a
// 60-minute meeting held to 1200 kept 68 of 120 key points, at 3600 it
// kept 89, with the first words as soon (behavior.md 5.31c).
func SummaryChars(length time.Duration) int {
	return min(max(int(length.Minutes()/20*12)*100, 1200), 3600)
}

// RenderSummaryPrompt fills template variables for a summary request;
// chars is the length limit for {{SUMMARY_CHARS}} (0: the shortest).
func RenderSummaryPrompt(template, mainLanguage, transcriptRecord string, chars int) string {
	return RenderSummaryPromptWithOptions(template, mainLanguage, transcriptRecord, chars, "", "", nil)
}

// summarySpeakers says who the transcript's labels are, after any template.
const summarySpeakers = `Speakers: in the transcript, "Me" is the user, who recorded the meeting, and "Them" is the other side. In the summary and the to-dos, write "you" in the user's main language for the user (你 in Chinese) and "the other side" (对方 in Chinese) for Them; never write the labels Me or Them.`

// OwnWordsRule keeps the instructions' English out of an answer in another
// language: a Chinese summary wrote "transcript 中未提及" (#4026). It
// follows every template, the user's own too.
const OwnWordsRule = `Write the answer entirely in its language, words taken from these instructions too: in a Chinese answer, write 会议记录 for "transcript", never the English word. Names and terms keep the spelling they have in the transcript.`

// SummaryWindows cuts a long transcript into windows of at most maxWords
// words (0: summaryWindowWords) as a dictation's long text is cut into
// parts (compose.PiecesOf): at lines, about as long as each other, a line
// longer than a window at its sentences.
func SummaryWindows(text string, maxWords int) []string {
	text = strings.TrimSpace(text)
	if text == "" {
		return nil
	}
	var out []string
	for _, p := range compose.PiecesOf(text, settings.Or(maxWords, summaryWindowWords)) {
		out = append(out, p.Text)
	}
	return out
}

// ParseSummary decodes model output (JSON, fenced JSON, or plain text body).
func ParseSummary(raw string) (Summary, error) {
	raw = normalizeSummaryPayload(raw)
	if raw == "" {
		return Summary{}, fmt.Errorf("meeting: empty summary")
	}
	var payload summaryPayload
	if json.Unmarshal([]byte(raw), &payload) == nil {
		if s := summaryFromPayload(payload); s.Body != "" || len(s.Takeaways) > 0 || len(s.Todos) > 0 {
			if s.Title == "" {
				s.Title = "Transcript Summary"
			}
			if s.GeneratedAt.IsZero() {
				s.GeneratedAt = time.Now()
			}
			return s, nil
		}
	}
	body := strings.TrimSpace(raw)
	if body == "" {
		return Summary{}, fmt.Errorf("meeting: summary not parseable")
	}
	return Summary{Title: "Transcript Summary", Body: body, GeneratedAt: time.Now()}, nil
}

// summaryBlock is the summary a model nests under "transcript_summary";
// some put the to-dos in there too.
type summaryBlock struct {
	Title     string   `json:"title"`
	Summary   string   `json:"summary"`
	Body      string   `json:"body"`
	Content   string   `json:"content"`
	Takeaways []string `json:"takeaways"`
	TodoList  []string `json:"todo_list"`
	TodoItems []string `json:"todoItems"`
	Todos     []string `json:"todos"`
}

type summaryPayload struct {
	TranscriptSummary *summaryBlock `json:"transcript_summary"`
	summaryBlock
}

func summaryFromPayload(p summaryPayload) Summary {
	block := p.TranscriptSummary
	if block == nil {
		block = &summaryBlock{}
	}
	title := pickText(block.Title, p.Title)
	body := pickText(block.Summary, block.Content, block.Body, p.Summary, p.Body, p.Content)
	var takeaways []string
	for _, list := range [][]string{block.Takeaways, p.Takeaways} {
		if takeaways = cleanTodos(list); len(takeaways) > 0 {
			break
		}
	}
	var todos []string
	for _, list := range [][]string{p.TodoList, p.TodoItems, p.Todos, block.TodoList, block.TodoItems, block.Todos} {
		if todos = cleanTodos(list); len(todos) > 0 {
			break
		}
	}
	return Summary{Title: title, Body: body, Takeaways: takeaways, Todos: todos}
}

func pickText(parts ...string) string {
	for _, p := range parts {
		if s := strings.TrimSpace(p); s != "" {
			return s
		}
	}
	return ""
}

// cleanTodos drops empty and repeated to-dos: a model caught in a loop
// wrote one to-do 115 times in a 60-minute summary.
func cleanTodos(in []string) []string {
	var out []string
	seen := map[string]bool{}
	for _, t := range in {
		if s := strings.TrimSpace(t); s != "" && !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	return out
}

func normalizeSummaryPayload(text string) string {
	t := strings.TrimSpace(text)
	if strings.HasPrefix(t, "```") {
		lines := strings.Split(t, "\n")
		if len(lines) >= 2 {
			lines = lines[1:]
			if strings.TrimSpace(lines[len(lines)-1]) == "```" {
				lines = lines[:len(lines)-1]
			}
			t = strings.TrimSpace(strings.Join(lines, "\n"))
		}
	}
	// Only JSON replaces the text: prose that mentions {braces} stays whole.
	if j := extractJSONObject(t); j != "" && json.Valid([]byte(j)) {
		return j
	}
	return t
}

// extractJSONObject returns the first {…} object in text. A model may
// leave the last braces out ("flash" models do): an object still open at
// the end of the text, outside a string, is closed.
func extractJSONObject(text string) string {
	start := strings.IndexByte(text, '{')
	if start < 0 {
		return ""
	}
	depth := 0
	inString := false
	escaped := false
	for i := start; i < len(text); i++ {
		c := text[i]
		if inString {
			if escaped {
				escaped = false
				continue
			}
			if c == '\\' {
				escaped = true
				continue
			}
			if c == '"' {
				inString = false
			}
			continue
		}
		if c == '"' {
			inString = true
			continue
		}
		if c == '{' {
			depth++
		} else if c == '}' {
			depth--
			if depth == 0 {
				return text[start : i+1]
			}
		}
	}
	if depth > 0 && !inString {
		return strings.TrimRight(text[start:], " \t\r\n,") + strings.Repeat("}", depth)
	}
	return ""
}

// SummaryChat is the minimal LLM surface summary generation needs.
type SummaryChat interface {
	Chat(ctx context.Context, req llm.Request) (llm.Response, error)
}

// SummarizeOptions configures standalone meeting summarization (e.g. iOS / CLI)
// using the same whole-meeting-first + duration-scaled + tooLong-window-fallback
// pipeline as desktop Manager.
type SummarizeOptions struct {
	Template     string
	TemplateID   string
	Instruction  string
	Notes        []SessionNote
	Segments     []Segment
	SpeakerNames map[string]string
	MainLanguage string
	Transcript   string
	Duration     time.Duration
	LocalLLM     bool
	OnDraft      func(Summary)
}

type summaryPromptConfig struct {
	template    string
	templateID  string
	instruction string
	notes       []SessionNote
}

// Summarize runs whole-meeting-first summarization with duration-scaled target
// length (`SummaryChars`), falling back to 3000-word hierarchical windows only
// when the provider reports context-length overflow (or when LocalLLM is true).
func Summarize(ctx context.Context, chat SummaryChat, opts SummarizeOptions) (Summary, error) {
	mainLang := strings.TrimSpace(opts.MainLanguage)
	if mainLang == "" {
		mainLang = "the language most of the transcript is in"
	}
	record := strings.TrimSpace(opts.Transcript)
	if len(opts.Segments) > 0 {
		if formatted := TranscriptRecordWithNotes(opts.Segments, opts.SpeakerNames, opts.Notes); formatted != "" {
			record = formatted
		}
	}
	var draft func(string)
	if opts.OnDraft != nil {
		draft = func(raw string) { opts.OnDraft(partialSummary(raw)) }
	}
	cfg := summaryPromptConfig{
		template:    opts.Template,
		templateID:  opts.TemplateID,
		instruction: opts.Instruction,
		notes:       opts.Notes,
	}
	chars := SummaryChars(opts.Duration)
	first := wholeMeeting
	if opts.LocalLLM {
		first = summaryWindowWords
	}
	sum, err := generateSummaryWithConfig(ctx, chat, cfg, mainLang, record, first, 1, chars, draft)
	if err != nil && !opts.LocalLLM && first != summaryWindowWords && tooLong(err) {
		sum, err = generateSummaryWithConfig(ctx, chat, cfg, mainLang, record, summaryWindowWords, 1, chars, draft)
	}
	return sum, err
}

// GenerateSummary runs a hierarchical summary over transcriptRecord (Voxt 1.x flow).
func GenerateSummary(ctx context.Context, chat SummaryChat, template, mainLanguage, transcriptRecord string) (Summary, error) {
	return generateSummary(ctx, chat, template, mainLanguage, transcriptRecord, summaryWindowWords, 1, 0, nil)
}

func generateSummary(ctx context.Context, chat SummaryChat, template, mainLanguage, transcriptRecord string, window, together, chars int, draft func(text string)) (Summary, error) {
	return generateSummaryWithConfig(ctx, chat, summaryPromptConfig{template: template}, mainLanguage, transcriptRecord, window, together, chars, draft)
}

func generateSummaryWithConfig(ctx context.Context, chat SummaryChat, cfg summaryPromptConfig, mainLanguage, transcriptRecord string, window, together, chars int, draft func(text string)) (Summary, error) {
	if chat == nil {
		return Summary{}, fmt.Errorf("meeting: no language model")
	}
	units := SummaryWindows(strings.TrimSpace(transcriptRecord), window)
	if len(units) == 0 {
		return Summary{}, fmt.Errorf("meeting: empty transcript")
	}
	for joining := false; ; joining = true {
		outputs, err := summarizeWindowGroup(ctx, chat, cfg, mainLanguage, units, window, together, chars, joining, draft)
		if err != nil {
			return Summary{}, err
		}
		if len(outputs) == 1 {
			return ParseSummary(outputs[0])
		}
		// At most half a window each, so two summaries share a request and
		// every round halves them: a long summary in a small window would
		// otherwise stay alone in its request round after round.
		most := max(window/2, 1)
		units = make([]string, len(outputs))
		for i, o := range outputs {
			units[i] = compose.Head(summaryPart(i, o), most)
		}
	}
}

// summaryJoin goes before the prompt of a joining round. Given the parts'
// summaries as JSON in place of a transcript, the model answered with the
// last one nearly as it was, and a window of one sentence became the
// meeting's summary (3 of 7 runs on a 60-minute meeting).
const summaryJoin = "The transcript below is not a conversation: it is the summaries of consecutive parts of one meeting, in order. Write the summary of the whole meeting from all of the parts, giving each its due, following these instructions.\n\n"

// summaryPart is a part's summary as plain text for a joining round.
func summaryPart(i int, output string) string {
	s, err := ParseSummary(output)
	if err != nil {
		return fmt.Sprintf("Part %d:\n%s", i+1, output)
	}
	text := fmt.Sprintf("Part %d: %s\n%s", i+1, s.Title, s.Body)
	if len(s.Takeaways) > 0 {
		text += "\nKey takeaways:\n- " + strings.Join(s.Takeaways, "\n- ")
	}
	if len(s.Todos) > 0 {
		text += "\nTo-dos:\n- " + strings.Join(s.Todos, "\n- ")
	}
	return text
}

func summarizeWindowGroup(ctx context.Context, chat SummaryChat, cfg summaryPromptConfig, mainLanguage string, units []string, window, together, chars int, joining bool, draft func(string)) ([]string, error) {
	groups := groupSummaryUnits(units, window)
	if len(groups) > 1 {
		chars = 0 // a window's summary: the meeting's length is for the last round
	}
	out := make([]string, len(groups))
	errs := make([]error, len(groups))
	llm.Together(len(groups), together, func(i int) {
		prompt := RenderSummaryPromptWithOptions(cfg.template, mainLanguage, strings.Join(groups[i], "\n\n"), chars, cfg.templateID, cfg.instruction, cfg.notes)
		if joining {
			prompt = summaryJoin + prompt
		}
		req := llm.Request{Messages: []llm.Message{{Role: llm.User, Content: prompt}}}
		if draft != nil && len(groups) == 1 {
			var soFar strings.Builder
			req.OnDelta = func(d string) {
				soFar.WriteString(d)
				draft(soFar.String())
			}
		}
		resp, err := chat.Chat(ctx, req)
		out[i], errs[i] = strings.TrimSpace(resp.Text), err
	})
	for _, err := range errs {
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

func groupSummaryUnits(units []string, limit int) [][]string {
	sizes := make([]int, len(units))
	for i, u := range units {
		sizes[i] = compose.Words(u)
	}
	var groups [][]string
	for _, k := range compose.Batches(sizes, limit) { // as a meeting's correction groups its lines
		groups, units = append(groups, units[:k]), units[k:]
	}
	return groups
}

// partialSummary is the title, body, takeaways, and to-dos of a summary the
// model is still writing: the JSON fields so far, even unclosed.
func partialSummary(text string) Summary {
	body := compose.PartialField(text, "summary")
	if body == "" {
		body = compose.PartialField(text, "content")
	}
	if body == "" {
		body = compose.PartialField(text, "body")
	}
	todos := compose.PartialStringArray(text, "todo_list")
	if len(todos) == 0 {
		todos = compose.PartialStringArray(text, "todoItems")
	}
	if len(todos) == 0 {
		todos = compose.PartialStringArray(text, "todos")
	}
	return Summary{
		Title:     compose.PartialField(text, "title"),
		Body:      body,
		Takeaways: cleanTodos(compose.PartialStringArray(text, "takeaways")),
		Todos:     cleanTodos(todos),
	}
}

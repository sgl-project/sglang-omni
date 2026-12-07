package meeting

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
)

const (
	VarTranscriptRecord = "{{TRANSCRIPT_RECORD}}"
	summaryWindowMax    = 12000
)

// DefaultSummaryPrompt is the built-in meeting summary template (Voxt 1.x en-transcript-summary.txt).
const DefaultSummaryPrompt = `Your task is to generate a clear, credible, and concise transcript summary based on the provided transcript and return one valid JSON object. Please strictly follow the requirements below:

User's main language:
{{USER_MAIN_LANGUAGE}}

Transcript:
` + VarTranscriptRecord + `

When generating the summary, please adhere to the following specifications:
1. Regardless of the language used in the transcript, the final summary must be output in the user's main language.
2. The main body of the summary should be within 1200 characters (for Chinese) or maintain equivalent conciseness (for non-Chinese languages), prioritizing efficiency over mere character count.
3. Prioritize extracting the following content:
   - Context and background
   - Key discussion points and notable viewpoints
   - Decisions reached or clear conclusions
   - Risks, blockers, and unresolved issues
   - Follow-up items that still need attention
4. If there are explicit or strongly implied to-do tasks in the transcript, include them in the "todo_list" field of the JSON.
5. Strictly base on the content of the transcript; do not fabricate any unmentioned facts. If information is insufficient, use conservative expressions.
6. The title should be brief and accurately summarize the transcript theme.
7. Translation rules:
   - Non-user-main-language content in the transcript must be translated into the user's main language.
   - Proper nouns, product names, URLs, and code snippets can be kept in their original form.
8. The content field is plain text only. Do not use markdown, bullets, tables, code fences, or HTML. If paragraph breaks are needed inside the JSON string, use normal JSON newline escapes. Do not double-escape line breaks.

The output must be JSON only, with no surrounding markdown or explanation, and must conform exactly to this JSON Schema:
{
  "type": "object",
  "additionalProperties": false,
  "required": ["transcript_summary", "todo_list"],
  "properties": {
    "transcript_summary": {
      "type": "object",
      "additionalProperties": false,
      "required": ["title", "content"],
      "properties": {
        "title": {
          "type": "string",
          "minLength": 1,
          "maxLength": 80,
          "description": "Brief transcript theme"
        },
        "content": {
          "type": "string",
          "minLength": 1,
          "description": "Plain-text summary covering context, key points, decisions, risks or blockers, and unresolved issues. Use JSON newline escapes only when paragraph breaks improve readability."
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

Note: If there are no to-do tasks, the "todo_list" field must be an empty array. Ensure the JSON is properly formatted, with no trailing commas, and the content accurately reflects the transcript in fluent, natural language conforming to the user's main language expression habits.`

// Summary is a generated meeting summary.
type Summary struct {
	Title       string
	Body        string
	Todos       []string
	GeneratedAt time.Time
}

// EncodeJSON stores a summary on the meetings table.
func (s Summary) EncodeJSON() (string, error) {
	var doc struct {
		Title       string   `json:"title"`
		Body        string   `json:"body"`
		Todos       []string `json:"todos"`
		GeneratedAt int64    `json:"generated_at"`
	}
	doc.Title = s.Title
	doc.Body = s.Body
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
		Todos       []string `json:"todos"`
		GeneratedAt int64    `json:"generated_at"`
	}
	if json.Unmarshal([]byte(raw), &doc) != nil {
		return Summary{}, false
	}
	s := Summary{Title: doc.Title, Body: doc.Body, Todos: doc.Todos}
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

// RenderSummaryPrompt fills template variables for a summary request.
func RenderSummaryPrompt(template, mainLanguage, transcriptRecord string) string {
	if strings.TrimSpace(template) == "" {
		template = DefaultSummaryPrompt
	}
	out := strings.TrimSpace(template)
	if !strings.Contains(out, asr.VarUserMainLanguage) {
		out += "\n\nUser main language: " + strings.TrimSpace(mainLanguage)
	} else {
		out = strings.ReplaceAll(out, asr.VarUserMainLanguage, strings.TrimSpace(mainLanguage))
	}
	if strings.Contains(out, VarTranscriptRecord) {
		out = strings.ReplaceAll(out, VarTranscriptRecord, transcriptRecord)
	} else {
		out += "\n\nTranscript:\n" + transcriptRecord
	}
	// The labels are the transcript's, not words for the summary: a
	// Chinese summary said 由 Me 负责 (11-15).
	return strings.TrimSpace(out) + "\n\n" + summarySpeakers + "\n\n" + OwnWordsRule
}

// summarySpeakers says who the transcript's labels are, after any template.
const summarySpeakers = `Speakers: in the transcript, "Me" is the user, who recorded the meeting, and "Them" is the other side. In the summary and the to-dos, write "you" in the user's main language for the user (你 in Chinese) and "the other side" (对方 in Chinese) for Them; never write the labels Me or Them.`

// OwnWordsRule keeps the instructions' English out of an answer in another
// language: a Chinese summary wrote "transcript 中未提及" (#4026). It
// follows every template, the user's own too.
const OwnWordsRule = `Write the answer entirely in its language, words taken from these instructions too: in a Chinese answer, write 会议记录 for "transcript", never the English word. Names and terms keep the spelling they have in the transcript.`

// SummaryWindows splits a long transcript for hierarchical summary (default 12000 runes per window).
func SummaryWindows(text string, maxRunes int) []string {
	if maxRunes <= 0 {
		maxRunes = summaryWindowMax
	}
	text = strings.TrimSpace(text)
	if text == "" {
		return nil
	}
	paragraphs := strings.Split(text, "\n")
	var chunks []string
	for _, p := range paragraphs {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		if len([]rune(p)) > maxRunes {
			chunks = append(chunks, splitLongText(p, maxRunes)...)
			continue
		}
		chunks = append(chunks, p)
	}
	if len(chunks) == 0 {
		return splitLongText(text, maxRunes)
	}
	var out []string
	var cur string
	for _, p := range chunks {
		candidate := p
		if cur != "" {
			candidate = cur + "\n" + p
		}
		if len([]rune(candidate)) > maxRunes {
			if cur != "" {
				out = append(out, cur)
			}
			cur = p
			continue
		}
		cur = candidate
	}
	if cur != "" {
		out = append(out, cur)
	}
	return out
}

func splitLongText(text string, max int) []string {
	runes := []rune(text)
	if len(runes) <= max {
		return []string{text}
	}
	var out []string
	for len(runes) > max {
		cut := max
		best := -1
		scanFrom := cut
		if scanFrom > max/2 {
			scanFrom = max / 2
		}
		for i := cut; i > scanFrom; i-- {
			if isSentenceBreak(runes[i-1]) {
				best = i
				break
			}
		}
		if best > 0 {
			cut = best
		}
		out = append(out, strings.TrimSpace(string(runes[:cut])))
		runes = []rune(strings.TrimSpace(string(runes[cut:])))
	}
	if len(runes) > 0 {
		out = append(out, string(runes))
	}
	return out
}

func isSentenceBreak(r rune) bool {
	switch r {
	case '.', '!', '?', '。', '！', '？', '\n':
		return true
	default:
		return false
	}
}

// ParseSummary decodes model output (JSON, fenced JSON, or plain text body).
func ParseSummary(raw string) (Summary, error) {
	raw = normalizeSummaryPayload(raw)
	if raw == "" {
		return Summary{}, fmt.Errorf("meeting: empty summary")
	}
	var payload summaryPayload
	if json.Unmarshal([]byte(raw), &payload) == nil {
		if s := summaryFromPayload(payload); s.Body != "" || len(s.Todos) > 0 {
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
	Body      string   `json:"body"`
	Content   string   `json:"content"`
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
	body := pickText(block.Content, block.Body, p.Body, p.Content)
	var todos []string
	for _, list := range [][]string{p.TodoList, p.TodoItems, p.Todos, block.TodoList, block.TodoItems, block.Todos} {
		if todos = cleanTodos(list); len(todos) > 0 {
			break
		}
	}
	return Summary{Title: title, Body: body, Todos: todos}
}

func pickText(parts ...string) string {
	for _, p := range parts {
		if s := strings.TrimSpace(p); s != "" {
			return s
		}
	}
	return ""
}

func cleanTodos(in []string) []string {
	var out []string
	for _, t := range in {
		if s := strings.TrimSpace(t); s != "" {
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

// GenerateSummary runs a hierarchical summary over transcriptRecord (Voxt 1.x flow).
func GenerateSummary(ctx context.Context, chat SummaryChat, template, mainLanguage, transcriptRecord string) (Summary, error) {
	return generateSummary(ctx, chat, template, mainLanguage, transcriptRecord, summaryWindowMax, 1)
}

// generateSummary is GenerateSummary with windows of at most window runes
// (settings.MeetingTuning.SummaryWindowRunes), together of a round's
// requests at once (Config.together).
func generateSummary(ctx context.Context, chat SummaryChat, template, mainLanguage, transcriptRecord string, window, together int) (Summary, error) {
	return summaryAfter(ctx, chat, template, mainLanguage, nil, transcriptRecord, window, together)
}

// summaryAfter is generateSummary of a transcript whose first windows
// were summarised while the meeting recorded (done, in order): only the
// rest, transcriptRecord, is summarised now, then all are joined.
func summaryAfter(ctx context.Context, chat SummaryChat, template, mainLanguage string, done []string, transcriptRecord string, window, together int) (Summary, error) {
	if chat == nil {
		return Summary{}, fmt.Errorf("meeting: no language model")
	}
	units := SummaryWindows(strings.TrimSpace(transcriptRecord), window)
	if len(units) == 0 && len(done) == 0 {
		return Summary{}, fmt.Errorf("meeting: empty transcript")
	}
	for first := true; ; first = false {
		var outputs []string
		if first {
			outputs = done
		}
		if len(units) > 0 {
			got, err := summarizeWindowGroup(ctx, chat, template, mainLanguage, units, window, together)
			if err != nil {
				return Summary{}, err
			}
			outputs = append(slices.Clone(outputs), got...)
		}
		if len(outputs) == 1 {
			return ParseSummary(outputs[0])
		}
		// At most half a window each, so two summaries share a request and
		// every round halves them: a long summary in a small window would
		// otherwise stay alone in its request round after round.
		most := min(4000, max((window-2)/2, 1))
		units = make([]string, len(outputs))
		for i, o := range outputs {
			r := []rune(strings.TrimSpace(o))
			if len(r) > most {
				r = r[:most]
			}
			units[i] = string(r)
		}
	}
}

// summaryNext is the user message of a window after the first when the
// windows go as turns of one conversation, as a dictation's pieces do
// (settings.MeetingTuning.SummarySeparate off): each answer is the summary
// of the meeting so far, so the last one is the summary.
const summaryNext = "Here is the next part of the same meeting's transcript. Write the summary of the whole meeting so far, the parts before included, in the same format and language as your last answer.\n\nTranscript:\n"

// summaryTurn asks for the summary of a window as the next turn after
// turns: the whole prompt for the first, so a meeting of one window asks
// as before, then summaryNext.
func summaryTurn(ctx context.Context, chat SummaryChat, template, mainLanguage string, turns []llm.Message, text string) (llm.Message, string, error) {
	ask := llm.Message{Role: llm.User, Content: RenderSummaryPrompt(template, mainLanguage, text)}
	if len(turns) > 0 {
		ask.Content = summaryNext + text
	}
	resp, err := chat.Chat(ctx, llm.Request{Messages: append(slices.Clone(turns), ask)})
	if err != nil {
		return ask, "", err
	}
	out := strings.TrimSpace(resp.Text)
	if out == "" { // no turn: the Messages API refuses an empty assistant message
		return ask, "", fmt.Errorf("meeting: empty summary")
	}
	return ask, out, nil
}

// summaryInTurns summarises transcriptRecord's windows one after another,
// each as the next turn after turns (the windows summarised while the
// meeting recorded); the summary is the last answer.
func summaryInTurns(ctx context.Context, chat SummaryChat, template, mainLanguage string, turns []llm.Message, transcriptRecord string, window int) (Summary, error) {
	if chat == nil {
		return Summary{}, fmt.Errorf("meeting: no language model")
	}
	units := SummaryWindows(strings.TrimSpace(transcriptRecord), window)
	if len(units) == 0 && len(turns) == 0 {
		return Summary{}, fmt.Errorf("meeting: empty transcript")
	}
	turns = slices.Clone(turns)
	for _, u := range units {
		ask, out, err := summaryTurn(ctx, chat, template, mainLanguage, turns, u)
		if err != nil {
			return Summary{}, err
		}
		turns = append(turns, ask, llm.Message{Role: llm.Assistant, Content: out})
	}
	return ParseSummary(turns[len(turns)-1].Content)
}

func summarizeWindowGroup(ctx context.Context, chat SummaryChat, template, mainLanguage string, units []string, window, together int) ([]string, error) {
	groups := groupSummaryUnits(units, window)
	out := make([]string, len(groups))
	errs := make([]error, len(groups))
	llm.Together(len(groups), together, func(i int) {
		prompt := RenderSummaryPrompt(template, mainLanguage, strings.Join(groups[i], "\n\n"))
		resp, err := chat.Chat(ctx, llm.Request{Messages: []llm.Message{{Role: llm.User, Content: prompt}}})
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
	var groups [][]string
	var cur []string
	curCount := 0
	for _, u := range units {
		bounded := u
		if len([]rune(bounded)) > limit {
			bounded = string([]rune(bounded)[:limit])
		}
		added := len([]rune(bounded))
		if len(cur) > 0 {
			added += 2
		}
		if len(cur) > 0 && curCount+added > limit {
			groups = append(groups, cur)
			cur = nil
			curCount = 0
		}
		cur = append(cur, bounded)
		curCount += added
	}
	if len(cur) > 0 {
		groups = append(groups, cur)
	}
	return groups
}

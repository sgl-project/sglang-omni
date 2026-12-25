package meeting

import (
	"context"
	"encoding/json"
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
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

// DefaultSummaryPrompt is the built-in meeting summary template (Voxt 1.x en-transcript-summary.txt).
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
4. If there are explicit or strongly implied to-do tasks in the transcript, include them in the "todo_list" field of the JSON.
5. Strictly base on the content of the transcript; do not fabricate any unmentioned facts. If information is insufficient, use conservative expressions. When a speaker corrects themselves ("ten, no, twenty"), take what they said last: a self-correction is not a disagreement.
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

// Others reports whether a line is what the other apps' sound said. Speakers
// are told apart only in a meeting that has such a line: with the microphone
// alone there is nobody to tell from the user. A line from before sources
// were kept goes by its speaker.
func Others(source Source, speaker, text string) bool {
	return (source == SourceSystem || source == "" && speaker != "me") && strings.TrimSpace(text) != ""
}

// OthersSpoke reports whether any of segs is Others.
func OthersSpoke(segs []Segment) bool {
	return slices.ContainsFunc(segs, func(s Segment) bool { return Others(s.Source, s.Speaker, s.Text) })
}

// SpeakerLabel is how a segment speaker appears in transcripts and exports.
func SpeakerLabel(speaker string, names map[string]string) string {
	if n := strings.TrimSpace(names[speaker]); n != "" {
		return n
	}
	switch speaker {
	case "me":
		return "Me"
	case "":
		return "Them"
	}
	// Preview numbers look like confirmed ones but cannot be renamed.
	id := speaker
	if n, ok := strings.CutPrefix(speaker, "~"); ok {
		id = "s" + n
	}
	if IsNumberedSpeaker(id) {
		return "Speaker " + id[1:]
	}
	return speaker
}

// TranscriptRecord formats segments for summary prompts (Voxt 1.x llmInputText).
// Its lines name their speakers only once the others spoke (Others).
func TranscriptRecord(segs []Segment, names map[string]string) string {
	return transcriptRecord(segs, names, OthersSpoke(segs))
}

func transcriptRecord(segs []Segment, names map[string]string, named bool) string {
	lines := make([]string, 0, len(segs))
	for _, seg := range segs {
		text := strings.TrimSpace(seg.Text)
		if text == "" {
			continue
		}
		if !named {
			lines = append(lines, text)
			continue
		}
		label := SpeakerLabel(seg.Speaker, names)
		if seg.Speaker == "me" && label != "Me" {
			label = "Me (" + label + ")"
		}
		lines = append(lines, fmt.Sprintf("%s：%s", label, text))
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
	if strings.TrimSpace(template) == "" {
		template = DefaultSummaryPrompt
	}
	out := strings.TrimSpace(template)
	if !strings.Contains(out, asr.VarUserMainLanguage) {
		out += "\n\nUser main language: " + strings.TrimSpace(mainLanguage)
	} else {
		out = strings.ReplaceAll(out, asr.VarUserMainLanguage, strings.TrimSpace(mainLanguage))
	}
	out = strings.ReplaceAll(out, VarSummaryChars, strconv.Itoa(max(chars, SummaryChars(0))))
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
// leave the last braces out ("flash" models do), and one that stops at its
// output limit leaves a string, lists and objects open. Then a key whose
// value did not come goes, a string ends where it is still whole
// (wholeEnd), and what is open is closed. Closed this way, the object is
// returned only when it holds a summary: prose that ends in an object of
// its own stays whole. The caller checks that the result is JSON.
func extractJSONObject(text string) string {
	start := strings.IndexByte(text, '{')
	if start < 0 {
		return ""
	}
	var open []byte // the closing bracket of each object and list still open
	quote := -1     // where the string the scan is in began
	comma := -1     // the last comma outside a string
	escaped := false
	for i := start; i < len(text); i++ {
		c := text[i]
		if quote >= 0 {
			if escaped {
				escaped = false
				continue
			}
			if c == '\\' {
				escaped = true
				continue
			}
			if c == '"' {
				quote = -1
			}
			continue
		}
		switch c {
		case '"':
			quote = i
		case ',':
			comma = i
		case '{':
			open = append(open, '}')
		case '[':
			open = append(open, ']')
		case '}', ']':
			if open = open[:len(open)-1]; len(open) == 0 {
				return text[start : i+1]
			}
		}
	}
	rest := text[start:]
	switch {
	case open[len(open)-1] == '}' && comma >= 0 && loneKey.MatchString(text[comma+1:]):
		rest = text[start:comma]
	case quote >= 0:
		rest = text[start:wholeEnd(text, quote)] + `"`
	}
	slices.Reverse(open)
	closed := strings.TrimRight(rest, " \t\r\n,") + string(open)
	var payload summaryPayload
	if json.Unmarshal([]byte(closed), &payload) != nil {
		return ""
	}
	if s := summaryFromPayload(payload); s.Body == "" && len(s.Todos) == 0 {
		return ""
	}
	return closed
}

var (
	// loneKey is what follows an object's last comma when the text ends
	// in a key, whole or not, or after its colon.
	loneKey = regexp.MustCompile(`^\s*"(?:\\.|[^"\\])*"?\s*:?\s*$`)
	// halfEscape is an escape that the end of the text cuts short: \, \u12,
	// or the first escape of a surrogate pair with what came of the second.
	halfEscape = regexp.MustCompile(`^\\(?:u[0-9a-fA-F]{0,3}|u[dD][89abAB][0-9a-fA-F]{2}(?:\\(?:u[0-9a-fA-F]{0,3})?)?)?$`)
)

// wholeEnd is where the JSON string that begins at text[quote], and that
// text cuts short, still ends whole: before an escape or a character cut
// in half, at most 11 bytes back (a surrogate pair less its last digit).
// JSON refuses half an escape and reads half a pair or half a character
// as U+FFFD.
func wholeEnd(text string, quote int) int {
	for end := len(text); end > quote && len(text)-end <= 11; end-- {
		if tail := text[end:]; tail != "" && !halfEscape.MatchString(tail) && utf8.FullRuneInString(tail) {
			continue // this would drop whole text, not what the cut left
		}
		var s string
		if json.Unmarshal([]byte(text[quote:end]+`"`), &s) == nil && !strings.HasSuffix(s, "\uFFFD") {
			return end
		}
	}
	return len(text) // nothing cut in half: the string ends where the text does
}

// SummaryChat is the minimal LLM surface summary generation needs.
type SummaryChat interface {
	Chat(ctx context.Context, req llm.Request) (llm.Response, error)
}

// GenerateSummary runs a hierarchical summary over transcriptRecord (Voxt 1.x flow).
func GenerateSummary(ctx context.Context, chat SummaryChat, template, mainLanguage, transcriptRecord string) (Summary, error) {
	return generateSummary(ctx, chat, template, mainLanguage, transcriptRecord, summaryWindowWords, 1, 0, nil)
}

// generateSummary is GenerateSummary with windows of at most window words
// (settings.MeetingTuning.SummaryWindowWords), together of a round's
// requests at once (Config.together): each window is summarised on its
// own, then the summaries are joined, round after round, into one.
// draft, when set, gets the answer so far of a round of one request: the
// summary itself. chars is the summary's length limit (SummaryChars); the
// windows and the joining rounds before the last write the shortest.
func generateSummary(ctx context.Context, chat SummaryChat, template, mainLanguage, transcriptRecord string, window, together, chars int, draft func(text string)) (Summary, error) {
	if chat == nil {
		return Summary{}, fmt.Errorf("meeting: no language model")
	}
	units := SummaryWindows(strings.TrimSpace(transcriptRecord), window)
	if len(units) == 0 {
		return Summary{}, fmt.Errorf("meeting: empty transcript")
	}
	for joining := false; ; joining = true {
		outputs, err := summarizeWindowGroup(ctx, chat, template, mainLanguage, units, window, together, chars, joining, draft)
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
	if len(s.Todos) > 0 {
		text += "\nTo-dos:\n- " + strings.Join(s.Todos, "\n- ")
	}
	return text
}

func summarizeWindowGroup(ctx context.Context, chat SummaryChat, template, mainLanguage string, units []string, window, together, chars int, joining bool, draft func(string)) ([]string, error) {
	groups := groupSummaryUnits(units, window)
	if len(groups) > 1 {
		chars = 0 // a window's summary: the meeting's length is for the last round
	}
	out := make([]string, len(groups))
	errs := make([]error, len(groups))
	llm.Together(len(groups), together, func(i int) {
		prompt := RenderSummaryPrompt(template, mainLanguage, strings.Join(groups[i], "\n\n"), chars)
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

// partialSummary is the title and text of a summary the model is still
// writing: the JSON's "title" and "content" strings so far, even unclosed.
func partialSummary(text string) Summary {
	return Summary{Title: compose.PartialField(text, "title"), Body: compose.PartialField(text, "content")}
}

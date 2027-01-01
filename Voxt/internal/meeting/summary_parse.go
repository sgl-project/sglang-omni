package meeting

import (
	"bytes"
	"encoding/json"
	"fmt"
	"regexp"
	"slices"
	"strings"
	"time"
	"unicode/utf8"
)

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
	Title     string       `json:"title"`
	Summary   string       `json:"summary"`
	Body      string       `json:"body"`
	Content   string       `json:"content"`
	Takeaways summaryItems `json:"takeaways"`
	TodoList  summaryItems `json:"todo_list"`
	TodoItems summaryItems `json:"todoItems"`
	Todos     summaryItems `json:"todos"`
}

// summaryItems is a list of to-dos or takeaways. A model may write them as
// one text or as objects ({"task": "Send the contract", "owner": "Sam"}),
// and the rest of the summary is good then too.
type summaryItems []string

func (items *summaryItems) UnmarshalJSON(data []byte) error {
	*items = nil
	var text string
	if json.Unmarshal(data, &text) == nil {
		for _, line := range strings.Split(text, "\n") {
			*items = append(*items, strings.TrimLeft(line, "-*• \t"))
		}
		return nil
	}
	var list []json.RawMessage
	if json.Unmarshal(data, &list) != nil {
		list = []json.RawMessage{data}
	}
	for _, item := range list {
		*items = append(*items, itemText(item))
	}
	return nil
}

// itemText is an item's text, or the texts and numbers in an object, in the
// order they are written.
func itemText(item json.RawMessage) string {
	decoder := json.NewDecoder(bytes.NewReader(item))
	decoder.UseNumber()
	token, err := decoder.Token()
	if text, ok := token.(string); ok {
		return text
	}
	if err != nil || token != json.Delim('{') {
		return ""
	}
	var parts []string
	for decoder.More() {
		var value any
		if _, err := decoder.Token(); err != nil || decoder.Decode(&value) != nil {
			break
		}
		switch value.(type) {
		case string, json.Number:
			if text := strings.TrimSpace(fmt.Sprint(value)); text != "" {
				parts = append(parts, text)
			}
		}
	}
	return strings.Join(parts, " · ")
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
	for _, list := range []summaryItems{block.Takeaways, p.Takeaways} {
		if takeaways = cleanTodos(list); len(takeaways) > 0 {
			break
		}
	}
	var todos []string
	for _, list := range []summaryItems{p.TodoList, p.TodoItems, p.Todos, block.TodoList, block.TodoItems, block.Todos} {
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
	if s := summaryFromPayload(payload); s.Body == "" && len(s.Takeaways) == 0 && len(s.Todos) == 0 {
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

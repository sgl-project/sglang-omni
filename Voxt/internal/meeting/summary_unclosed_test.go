package meeting

import (
	"slices"
	"testing"
)

// A model may leave the summary's last brace out (seen from a remote
// "flash" model: two objects opened, one closed). The summary is still
// read, not shown to the user as raw JSON.
func TestParseSummaryUnclosedObject(t *testing.T) {
	for name, raw := range map[string]string{
		"the outer brace is missing":   `{"transcript_summary":{"title":"Short talk","content":"They said hello.","todo_list":[]}`,
		"both braces are missing":      `{"transcript_summary":{"title":"Short talk","content":"They said hello."`,
		"fenced, one brace missing":    "```json\n{\"transcript_summary\":{\"title\":\"Short talk\",\"content\":\"They said hello.\"}\n```",
		"todos inside the inner block": `{"transcript_summary":{"title":"Short talk","content":"They said hello.","todo_list":["Call back"]}`,
	} {
		s, err := ParseSummary(raw)
		if err != nil || s.Title != "Short talk" || s.Body != "They said hello." {
			t.Errorf("%s: %+v, %v", name, s, err)
		}
		if name == "todos inside the inner block" && (len(s.Todos) != 1 || s.Todos[0] != "Call back") {
			t.Errorf("%s: todos %q", name, s.Todos)
		}
	}
	// Plain text that only mentions a brace stays the body it is.
	if s, err := ParseSummary("They talked about {braces} and left."); err != nil || s.Body != "They talked about {braces} and left." {
		t.Errorf("plain text: %+v, %v", s, err)
	}
}

// An answer that stops at the model's output limit ends in the middle of
// the summary's text, of a to-do or of a key. What came is read as far as
// it came, not shown to the user as raw JSON under the title "Transcript
// Summary".
func TestParseSummaryCutShort(t *testing.T) {
	const head = `{"transcript_summary":{"title":"Short talk","content":`
	for name, c := range map[string]struct {
		raw, body string
		todos     []string
	}{
		"in the text":    {head + `"They said hello.\n\nThen they pla`, "They said hello.\n\nThen they pla", nil},
		"in an escape":   {head + `"They said \"hello\" and left\`, `They said "hello" and left`, nil},
		"in a character": {head + "\"他们说了你好\xe3\x80", "他们说了你好", nil},
		"in a pair":      {head + `"They cheered \ud83c\udf8`, "They cheered", nil},
		"fenced":         {"```json\n" + head + `"They said he`, "They said he", nil},
		"in a to-do":     {head + `"They said hello."},"todo_list":["Call back","Send the no`, "They said hello.", []string{"Call back", "Send the no"}},
		"between to-dos": {head + `"They said hello."},"todo_list":["Call back",`, "They said hello.", []string{"Call back"}},
		"in a key":       {head + `"They said hello."},"todo_li`, "They said hello.", nil},
		"after a key":    {head + `"They said hello."},"todo_list":`, "They said hello.", nil},
	} {
		s, err := ParseSummary(c.raw)
		if err != nil || s.Title != "Short talk" || s.Body != c.body || !slices.Equal(s.Todos, c.todos) {
			t.Errorf("%s: %+v, %v", name, s, err)
		}
	}
	// Closed, an answer may still be no summary: a quote the model did not
	// escape ends the text early, JSON has no escape \d, the text may be a
	// list, and prose may end in an object of its own. It stays the text it
	// is rather than a guess.
	for name, raw := range map[string]string{
		"a quote not escaped": head + `"Sam said "ship it" and they moved on to the bud`,
		"no such escape":      head + `"They said hello."},"todo_list":["Search the logs for \d+ and it`,
		"text in a list":      `{"todo_list":["Call back"],"transcript_summary":{"title":"Short talk","content":["They said he`,
		"no summary in it":    `I found no meeting in {"speaker":"Me","text":"Hel`,
	} {
		if s, err := ParseSummary(raw); err != nil || s.Title != "Transcript Summary" || s.Body != raw {
			t.Errorf("%s: %+v, %v", name, s, err)
		}
	}
}

// A model may write the to-dos or the takeaways as one text or as objects.
// The summary was shown as raw JSON then, without its to-dos.
func TestParseSummaryItemsOfOtherShapes(t *testing.T) {
	const head = `{"transcript_summary":{"title":"Short talk","summary":"They said hello.","takeaways":`
	for name, c := range map[string]struct {
		raw              string
		takeaways, todos []string
	}{
		"to-dos as objects": {head + `["Ship it"]},"todo_list":[{"task":"Send the contract","owner":"Sam","day":3,"done":false,"note":null},"Call back"]}`,
			[]string{"Ship it"}, []string{"Send the contract · Sam · 3", "Call back"}},
		"to-dos in one text":  {head + `[]},"todo_list":"- Send the contract\n- Call back"}`, nil, []string{"Send the contract", "Call back"}},
		"an empty text":       {head + `"Ship it"},"todo_list":""}`, []string{"Ship it"}, nil},
		"one object":          {head + `null},"todo_list":{"task":"Call back"}}`, nil, []string{"Call back"}},
		"cut in an object":    {head + `["Ship it"]},"todo_list":[{"task":"Send the contract","owner":"Sa`, []string{"Ship it"}, []string{"Send the contract · Sa"}},
		"objects as the gist": {head + `[{"point":"Ship it","reason":"It is ready"}]},"todo_list":[]}`, []string{"Ship it · It is ready"}, nil},
	} {
		s, err := ParseSummary(c.raw)
		if err != nil || s.Title != "Short talk" || s.Body != "They said hello." ||
			!slices.Equal(s.Takeaways, c.takeaways) || !slices.Equal(s.Todos, c.todos) {
			t.Errorf("%s: %+v, %v", name, s, err)
		}
	}
}

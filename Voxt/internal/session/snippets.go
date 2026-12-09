package session

import (
	"regexp"
	"strings"
	"unicode"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
)

// insertSnippet delivers text's snippet when text is only its trigger
// ("My email address."): as saved, not the language model's text, which
// would rewrite it (an early clean-up may have asked the model already).
// It reports whether it did.
func (r *run) insertSnippet(text string) bool {
	s, ok := snippet.Whole(text, r.snippets)
	if !ok {
		return false
	}
	r.logf("info", "the snippet %s was inserted for its trigger", r.logText(s.Trigger))
	r.finish(Done, nil, snippet.Alone(s.Text), r.transcribeOpts())
	return true
}

// spaced is result with Chinese spaced from English words and numbers
// (compose.SpaceCJK), whichever way it came (the language model, the
// recognised text, a retry), the user's snippets as they were saved.
func (r *run) spaced(result string) string {
	var keep []string
	for _, s := range r.snippets {
		keep = append(keep, strings.Split(s.Text, "\n")...)
	}
	return compose.SpaceCJK(result, keep...)
}

// expandSnippets replaces the triggers in a Transcribe's result with
// their snippets, after the language model, so that it cannot change
// them. text is what the model was given, unmarked: the model got its
// triggers marked (transcribeInput), and a mark it kept is its snippet
// even where it changed the words inside (snippet.Restore). Only the
// triggers said are replaced: one the model wrote itself ("my mail" made
// "my email") stays as written.
func (r *run) expandSnippets(text, result string) string {
	_, said := snippet.Mark(text, r.snippets)
	if len(said) == 0 {
		return result
	}
	expanded := snippet.Restore(result, said, said)
	if expanded != result {
		r.logf("info", "snippets replaced their triggers: %s", r.logText(expanded))
	}
	return expanded
}

// fitSnippets puts the snippets into a Transcribe's clean-up (output, of
// text) and, when one came in, cleans it up once more (wall 162): the
// first clean-up saw only their triggers, so the layout around a snippet
// (a line break before an address, the punctuation after it) never
// fitted its text. The second request, with request's settings, gets the
// snippets' text unmarked, so a trigger inside one stays as written. Its
// answer is kept only when every snippet's text is in it (snippetPattern);
// otherwise, or when it fails, the first stays, which is also what a
// deadline during it delivers.
func (r *run) fitSnippets(text string, output cleanupOutput, request cleanupRequest) cleanupOutput {
	expanded := r.expandSnippets(text, output.text)
	first := output.text
	output.text, output.snippetsIn = expanded, true
	if expanded == first {
		return output
	}
	r.m.offerCleanupFallback(r, output, request.generation)
	in := r.transcribeInput("")
	in.Text = expanded
	parts, err := compose.BuildParts(in)
	fitted := ""
	if err == nil {
		fitted, _, err = r.cleanParts(expanded, parts, nil, request)
	}
	if err != nil || strings.TrimSpace(fitted) == "" {
		r.logf("warning", "snippets stay as placed: %v", err)
		return output
	}
	for _, s := range r.snippets {
		if p := snippetPattern(s.Text); p.MatchString(expanded) && !p.MatchString(fitted) {
			r.logf("warning", "snippets stay as placed: the second clean-up changed one: %s", r.logText(fitted))
			return output
		}
	}
	r.logf("info", "snippets fitted to their sentence: %s", r.logText(fitted))
	output.text = fitted
	return output
}

// snippetPattern matches a snippet's text as saved, apart from a line
// break that became a space, comma or semicolon, and spaces beside Chinese
// characters (added or dropped): "1,000" and "New York" must stay.
func snippetPattern(text string) *regexp.Regexp {
	han := func(c rune) bool { return unicode.Is(unicode.Han, c) }
	var lines []string
	for _, line := range strings.Split(strings.TrimSpace(text), "\n") {
		var b strings.Builder
		rs := []rune(strings.TrimSpace(line))
		for i, c := range rs {
			switch {
			case unicode.IsSpace(c):
				if unicode.IsSpace(rs[i-1]) {
					continue
				}
				j := i
				for unicode.IsSpace(rs[j]) {
					j++
				}
				if han(rs[i-1]) || han(rs[j]) {
					b.WriteString(`\s*`)
				} else {
					b.WriteString(`\s+`)
				}
				continue
			case i > 0 && !unicode.IsSpace(rs[i-1]) && han(c) != han(rs[i-1]):
				b.WriteString(`\s*`)
			}
			b.WriteString(regexp.QuoteMeta(string(c)))
		}
		lines = append(lines, b.String())
	}
	return regexp.MustCompile(strings.Join(lines, `\s*[,，;；]?\s*`))
}

// draftSnippets is a clean-up streaming in with its marked triggers as
// their snippets, so the card shows no marks; parts are what the model
// was given (a draft of text without marks is left as it is).
func (r *run) draftSnippets(draft string, parts []compose.Part) string {
	var said []snippet.Snippet
	for _, p := range parts {
		if strings.Contains(p.Text, snippet.Open) {
			_, s := snippet.Mark(snippet.Unmark(p.Text), r.snippets)
			said = append(said, s...)
		}
	}
	if len(said) == 0 {
		return draft
	}
	return snippet.Restore(draft, nil, said)
}

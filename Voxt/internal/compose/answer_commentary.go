package compose

import (
	"regexp"
	"strings"
	"unicode"
)

// This file is the tag-less half of the clean-up's output contract
// (#4086): a model that ignores the <output> tags and thinks out loud —
// its deliberation about the edits, then the final text — still shows
// and inserts only the cleaned text. A clean-up only lightly edits, so
// the final text's sentences share most of their characters with the
// input and the deliberation does not.

// folded is s for comparison: lower case, without spaces, punctuation
// or symbols.
func folded(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for _, r := range strings.ToLower(s) {
		if !unicode.IsSpace(r) && !unicode.IsPunct(r) && !unicode.IsSymbol(r) {
			b.WriteRune(r)
		}
	}
	return b.String()
}

// inputShare is the fraction of seg's bigrams that occur in in, both
// folded: the cleaned text consists of the input's material.
func inputShare(seg, in string) float64 {
	s, t := []rune(seg), []rune(in)
	if len(s) < 2 {
		return 0
	}
	have := make(map[[2]rune]bool, len(t))
	for i := 0; i+1 < len(t); i++ {
		have[[2]rune{t[i], t[i+1]}] = true
	}
	hit := 0
	for i := 0; i+1 < len(s); i++ {
		if have[[2]rune{s[i], s[i+1]}] {
			hit++
		}
	}
	return float64(hit) / float64(len(s)-1)
}

// writtenNumber is a number as the clean-up writes it, with a short unit: the
// spoken text has it in words ("下午三点半" → "15:30", "五百毫秒" → "500ms").
var writtenNumber = regexp.MustCompile(`\p{Nd}+\s?(?:[a-zA-Z]{1,4}\b|\p{Han})?`)

// explained is how a model quotes or points at a number that it changed
// (“三点半” → “15:30”): a remark, no cleaned text.
var explained = regexp.MustCompile(`["“”„«»「」『』→⇒]|['‘>=]\s*\p{Nd}`)

// spokenNumber reports whether a sentence is the cleaned text of a spoken
// number: without its digits, it is mostly the input's words.
func spokenNumber(sentence, in string) bool {
	if explained.MatchString(sentence) {
		return false
	}
	hit, all := 0.0, 0.0
	for i, words := range writtenNumber.Split(sentence, -1) {
		f := folded(words)
		if pairs := float64(len([]rune(f)) - 1); pairs > 0 {
			hit, all = hit+pairs*inputShare(f, in), all+pairs
		} else if i == 0 && !strings.Contains(in, f) {
			all++ // a single character before the number is a word (注：), after it a unit (°C)
		}
	}
	return hit >= 0.65*all
}

// besideSpan reports whether the sentence before the cleaned text's span, or
// after it, belongs to it: a short connector (嗯, OK), or a number that was
// spoken there. When the span has the input's words at that end already, the
// number is the model's: its answer to a dictated question, or a remark.
func besideSpan(seg, in string, span []string, after bool) bool {
	if len([]rune(folded(seg))) < 4 {
		return true
	}
	if !spokenNumber(seg, in) {
		return false
	}
	text := strings.Join(span, "")
	if after {
		last := strings.TrimSpace(text)
		question := strings.HasSuffix(last, "?") || strings.HasSuffix(last, "？")
		below := strings.HasSuffix(text, "\n")
		switch {
		case !question && !below:
			return true // the text goes on
		case question && below, strings.HasSuffix(text, "\n\n") && strings.HasSuffix(digits(text), digits(seg)):
			return false // an answer, or the text's last number once more
		}
	}
	said, kept := []rune(in), []rune(folded(text))
	n := min(len(said), len(kept), 8)
	if after {
		said, kept = said[len(said)-n:], kept[len(kept)-n:]
	}
	return inputShare(string(said[:n]), string(kept[:n])) < 0.5
}

// digits is the digits of s.
func digits(s string) string {
	return strings.Map(func(r rune) rune {
		if unicode.IsDigit(r) {
			return r
		}
		return -1
	}, s)
}

// sentences splits s after each sentence end (。！？!?, a newline, or "."
// before a space or the end), every piece keeping its ending; the last
// piece may be unfinished.
func sentences(s string) []string {
	rs := []rune(s)
	var out []string
	start := 0
	for i, r := range rs {
		if strings.ContainsRune("。！？!?\n", r) || r == '.' && (i+1 == len(rs) || rs[i+1] == ' ' || rs[i+1] == '\n') {
			out = append(out, string(rs[start:i+1]))
			start = i + 1
		}
	}
	if start < len(rs) {
		out = append(out, string(rs[start:]))
	}
	return out
}

// cleanedSpan is s from the first to the last sentence of the cleaned
// text: a sentence whose folded bigrams mostly occur in the folded
// input, with short connectors (嗯, OK) and spoken numbers next to such
// a sentence included (besideSpan). The clean-up's built-in contract
// allows only the cleaned text, so what a noncompliant model writes
// around it — its deliberation about the edits — is dropped; the
// sentences between the anchors stay, since a clean-up may reword one
// of them. ok is false when no sentence is the cleaned text: a
// wholesale rewrite (a custom prompt's translation, say), an input too
// short to tell its material from the model's words, or a stream that
// has not reached the final text yet — the caller then keeps the text
// as it is.
// shortcut: deliberation quoting a whole input sentence anchors that
// sentence too, and a reworded first or last sentence can fall outside the
// span (每月5日 for 每个月五号); both are rare next to the reported leak.
func cleanedSpan(s, input string) (string, bool) {
	in := folded(input)
	if len([]rune(in)) < 2 {
		// Under two runes the input has no bigrams, so no sentence can
		// be told from the model's words: keep the text as it is.
		return "", false
	}
	segs := sentences(s)
	first, last := -1, -1
	for i, seg := range segs {
		f := folded(seg)
		n := len([]rune(f))
		var anchor bool
		if n >= 4 {
			// An unfinished sentence anchors at a higher share: its
			// share still moves as it grows — a quoted fragment or a
			// coincidental pair reads as a half before the rest of the
			// words dilutes it.
			bar := 0.5
			if !terminated(seg) {
				bar = 0.65
			}
			anchor = inputShare(f, in) >= bar
		} else if n > 0 && terminated(seg) {
			// An exact short answer (Hi., 你好。): the whole input, or
			// contained in it. A connector that is not the input (OK,
			// 嗯 before the cleaned text) does not anchor; it keeps the
			// side of the sentence next to it, below. An empty segment
			// (a blank line) never anchors either: containment holds
			// for it trivially.
			anchor = f == in || strings.Contains(in, f) || strings.Contains(f, in)
		}
		if anchor {
			if first < 0 {
				first = i
			}
			last = i
		}
	}
	if first < 0 {
		return "", false
	}
	for first > 0 && besideSpan(segs[first-1], in, segs[first:last+1], false) {
		first--
	}
	for last+1 < len(segs) && besideSpan(segs[last+1], in, segs[first:last+1], true) {
		last++
	}
	return strings.TrimSpace(strings.Join(segs[first:last+1], "")), true
}

// terminated reports whether a sentence piece ends on a sentence end.
func terminated(seg string) bool {
	rs := []rune(strings.TrimRight(seg, " \t\r\n"))
	if len(rs) == 0 {
		return true
	}
	return strings.ContainsRune("。！？!?.", rs[len(rs)-1])
}

// deliberating reports whether a streaming tag-less answer has a
// finished sentence that is not the cleaned text, before any sentence
// of it has anchored: the model's deliberation, which the draft hides
// (#4086). A sentence still being typed passes through — it may be the
// cleaned text's start, and the draft corrects when it completes. An
// input too short for bigrams, or carrying control markup of its own,
// keeps the text as it is.
func deliberating(s, input string) bool {
	in := folded(input)
	if len([]rune(in)) < 2 || markupInput(input) {
		return false
	}
	for _, seg := range sentences(s) {
		if f := folded(seg); terminated(seg) && len([]rune(f)) >= 8 && inputShare(f, in) < 0.5 && !spokenNumber(seg, in) {
			return true
		}
	}
	return false
}

// markupInput reports whether the input itself carries the control or
// thinking markup whose answers keep their literal form: its draft
// keeps the literal-markup rules, with no deliberation hiding.
func markupInput(input string) bool {
	for _, tag := range thinkingTags {
		if strings.Contains(input, tag[0]) || strings.Contains(input, tag[1]) {
			return true
		}
	}
	for _, token := range controlTokens {
		if strings.Contains(input, token) {
			return true
		}
	}
	return false
}

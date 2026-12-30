package compose

import (
	"regexp"
	"slices"
	"strconv"
	"strings"
	"unicode"

	"golang.org/x/text/width"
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

// ownNumber reports whether a sentence that is mostly a number, which the
// clean-up writes in digits, is cleaned text: its other words are the input's,
// but for a unit (23 kg), and its number was said besides those that the text
// next to it has (kept, see bothClocks). The answer to a dictated question has a
// number that nobody said, and a remark repeats one of the text.
func ownNumber(sentence, in string, said []string, kept [2][]string) bool {
	foreign := 0.0
	for _, words := range writtenDigits.Split(sentence, -1) {
		if f := folded(words); f != "" {
			foreign += float64(len([]rune(f))-1) * (1 - inputShare(f, in))
		}
	}
	if foreign > 3 {
		return false
	}
	found := func(more ...string) int {
		return max(spoken(said, append(kept[0], more...)), spoken(said, append(kept[1], more...)))
	}
	before := found()
	for _, own := range bothClocks(sentence) {
		if number := inRow(own); number != "" && found(number) > before {
			return true
		}
	}
	return false
}

// spoken counts the written numbers that were said, each said one only once. It
// begins with the longest, and with those said in one word: 415 can also have
// been said as "four one five".
func spoken(said, written []string) (found int) {
	said, written = slices.Clone(said), slices.Clone(written)
	slices.SortStableFunc(written, func(a, b string) int { return len(b) - len(a) })
next:
	for _, number := range written {
		if i := slices.Index(said, number); i >= 0 {
			said[i] = ""
			found++
			continue
		}
		for i := range said {
			run := ""
			for j := i; j < len(said) && said[j] != "" && len(run) < len(number); j++ {
				if run += strings.TrimSuffix(said[j], "0"); j > i && run == number {
					clear(said[i : j+1])
					found++
					continue next
				}
			}
		}
	}
	return found
}

// inRow is the digits of numbers that stand in a row.
func inRow(numbers []string) string {
	if len(numbers) == 1 {
		return numbers[0]
	}
	return strings.ReplaceAll(strings.Join(numbers, ""), "0", "")
}

var (
	writtenDigits = regexp.MustCompile(`[0-9０-９]+`)
	afternoon     = regexp.MustCompile(`\b(?:1[3-9]|2[0-3])\s?[:点點时時]`)
	// numberWord is a number in digits, a word, or a character of another script.
	numberWord = regexp.MustCompile(`[0-9]+(?:,[0-9]{3})*(?:\s?(?:[百千万萬亿億]|hundred|thousand|million|billion))?|\p{Latin}+|[^\s-]`)
)

// bothClocks is the numbers of text as it is, and those with 15:30 as 3:30.
func bothClocks(text string) [2][]string {
	return [2][]string{numbers(text), numbers(twelveHour(text))}
}

// twelveHour is text with 15:30 as 3:30, which can have been said for it.
func twelveHour(text string) string {
	return afternoon.ReplaceAllStringFunc(width.Fold.String(text), func(clock string) string {
		hour, _ := strconv.Atoi(clock[:2])
		return strconv.Itoa(hour-12) + clock[2:]
	})
}

// numeral is the value of the number words. Numbers said in other languages
// than English, Chinese and Japanese are not known here.
var numeral = func() map[string]int {
	words := map[string]int{"幺": 1, "两": 2, "兩": 2, "十": 10, "百": 100, "千": 1000, "万": 1e4, "萬": 1e4, "亿": 1e8, "億": 1e8,
		"hundred": 100, "thousand": 1000, "million": 1e6, "billion": 1e9}
	for i, word := range strings.Fields("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen") {
		words[word] = i + 1
	}
	for i, word := range strings.Fields("twenty thirty forty fifty sixty seventy eighty ninety") {
		words[word] = 10*i + 20
	}
	for i, word := range strings.Split("一二三四五六七八九", "") {
		words[word] = i + 1
	}
	return words
}()

// spokenForms says in number words what is said without them.
var spokenForms = []struct {
	said   *regexp.Regexp
	number string
}{
	{regexp.MustCompile(`half past (\w+)`), "$1 thirty"},
	{regexp.MustCompile(`quarter past (\w+)`), "$1 fifteen"},
	{regexp.MustCompile(`and a half`), "five"},
	{regexp.MustCompile(`([点點时時])半`), "${1}三十,"},
	{regexp.MustCompile(`([点點])一刻`), "${1}十五,"},
	{regexp.MustCompile(`([点點])三刻`), "${1}四十五,"},
	{regexp.MustCompile(`([一二两兩三四五六七八九十百]\p{Han})半`), "${1}五"}, // 一个半
	{regexp.MustCompile(`百分之`), " "},
	{regexp.MustCompile(`([0-9一二三四五六七八九十百]+)分[之の]([0-9一二三四五六七八九十百]+)`), "$2/$1"}, // 三分之二 is written 2/3
	{regexp.MustCompile(`(^|[^十百千零〇])一[下直些定般共旦切]`), "$1 "},                       // no numbers, but for 十一下
	{regexp.MustCompile(`\bone (?:sec|second|moment)\b`), " "},
	{regexp.MustCompile(`(?m)^\s*[0-9]{1,2}[.)、]($|[^0-9])`), "$1"}, // the mark of a list item is no number
}

// numbers is the numbers of text, each as its digits without the zeros: "twelve
// hundred fifty", "一千二百五" and "1,250" are all 125. Only 10, 100 and so on
// keep one zero, to tell them from the one of "the last one" and 一个.
func numbers(text string) (all []string) {
	text = strings.ToLower(width.Fold.String(text))
	for _, form := range spokenForms {
		text = form.said.ReplaceAllString(text, form.number)
	}
	add := func(number string) {
		digits := strings.Map(func(r rune) rune {
			if r < '1' || r > '9' {
				return -1
			}
			return r
		}, number)
		if digits == "1" && strings.TrimLeft(number, "0") != "1" {
			digits = "10"
		}
		if digits != "" {
			all = append(all, digits)
		}
	}
	n := 0 // the number so far
	for _, word := range numberWord.FindAllString(text, -1) {
		value := numeral[word]
		switch {
		case value >= 100 || word == "十": // twelve hundred, 二十
			low := n % value
			n += max(low, 1)*value - low
		case value > 0 && (n%100 == 0 || n%10 == 0 && value < 10): // one hundred twenty, twenty four
			n += value
		case n%100 == 0 && (word == "and" || word == "零"): // one hundred and five, 一百零五
		default:
			add(strconv.Itoa(n))
			n = value
			if value == 0 {
				add(word)
			}
		}
	}
	add(strconv.Itoa(n))
	return all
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
// a sentence included (ownNumber). The clean-up's built-in contract
// allows only the cleaned text, so what a noncompliant model writes
// around it — its deliberation about the edits — is dropped; the
// sentences between the anchors stay, since a clean-up may reword one
// of them. ok is false when no sentence is the cleaned text: a
// wholesale rewrite (a custom prompt's translation, say), an input too
// short to tell its material from the model's words, or a stream that
// has not reached the final text yet — the caller then keeps the text
// as it is.
// shortcut: deliberation quoting a whole input sentence anchors that
// sentence too, and a heavily reworded first or last sentence can fall
// outside the span; both are rare next to the reported leak.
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
	said, kept := numbers(input), bothClocks(strings.Join(segs[first:last+1], ""))
	beside := func(seg string) bool {
		if len([]rune(folded(seg))) >= 4 && !ownNumber(seg, in, said, kept) {
			return false
		}
		for i, more := range bothClocks(seg) {
			kept[i] = append(kept[i], more...)
		}
		return true
	}
	for last+1 < len(segs) && beside(segs[last+1]) {
		last++
	}
	for first > 0 && beside(segs[first-1]) {
		first--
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
	said := numbers(input)
	for _, seg := range sentences(s) {
		if f := folded(seg); terminated(seg) && len([]rune(f)) >= 8 && inputShare(f, in) < 0.5 && !ownNumber(seg, in, said, [2][]string{}) {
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

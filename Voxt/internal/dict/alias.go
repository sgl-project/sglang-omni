package dict

import (
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/lang"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// Span is a match's byte range in the original text.
type Span struct {
	Start, End int
}

// Replace writes the enabled terms' spelling for their aliases in text,
// a transcript: aliases are, by definition, what speech recognition
// writes for a term ("Or Link" for Auralink). Latin aliases match whole
// words, ignoring case, any run of spaces for a space; Chinese,
// Japanese and Korean ones match anywhere. At each place the longest
// match wins, and a term already written as itself stays (so Replace
// changes its own output no further). An alias two terms share goes to
// the first.
func Replace(text string, terms []store.Term) string {
	text, _ = matchText(text, terms, false)
	return text
}

// FixCase writes each of words found in text, ignoring case, as the word
// is written, with Replace's matching (Latin whole words; the longest
// first, the earlier of two the same length). Nothing else changes.
func FixCase(text string, words []string) string {
	var ws [][]string
	for _, w := range words {
		if f := strings.Fields(w); len(f) > 0 {
			ws = append(ws, f)
		}
	}
	sort.SliceStable(ws, func(i, j int) bool { return len(strings.Join(ws[i], " ")) > len(strings.Join(ws[j], " ")) })
	var b strings.Builder
	for i := 0; i < len(text); {
		n := 0
		for _, w := range ws {
			if n = matchAt(text, i, w); n > 0 {
				b.WriteString(strings.Join(w, " "))
				break
			}
		}
		if n == 0 {
			_, n = utf8.DecodeRuneInString(text[i:])
			b.WriteString(text[i : i+n])
		}
		i += n
	}
	return b.String()
}

// Index is the byte offset of the first place text holds word, with
// FixCase's matching, or -1.
func Index(text, word string) int {
	w := strings.Fields(word)
	for i := 0; len(w) > 0 && i < len(text); {
		if matchAt(text, i, w) > 0 {
			return i
		}
		_, n := utf8.DecodeRuneInString(text[i:])
		i += n
	}
	return -1
}

// HighlightSpans finds enabled terms and their aliases in text with the
// same matching and overlap rules as Replace. Its spans are byte ranges
// in text, with the longest match at each place from left to right.
func HighlightSpans(text string, terms []store.Term) []Span {
	_, spans := matchText(text, terms, true)
	return spans
}

// matchText is the dictionary's one matcher. highlight keeps the input
// and collects its matches, including terms without aliases; otherwise it
// performs Replace's alias substitution.
func matchText(text string, terms []store.Term, highlight bool) (string, []Span) {
	type pattern struct {
		words []string // the alias (or term), split at its spaces
		term  string   // "" for a term itself: kept as written
		size  int      // characters, for the longest first
	}
	var patterns []pattern
	add := func(s, term string) {
		words := strings.Fields(s)
		if len(words) > 0 {
			patterns = append(patterns, pattern{words, term, utf8.RuneCountInString(strings.Join(words, " "))})
		}
	}
	for _, t := range terms {
		term := strings.TrimSpace(t.Term)
		if !t.Enabled || term == "" {
			continue
		}
		replaced := false
		for _, a := range t.Aliases {
			if a = strings.TrimSpace(a); a != "" && !strings.EqualFold(a, term) {
				add(a, term)
				replaced = true
			}
		}
		if replaced || highlight {
			add(term, "")
		}
	}
	if len(patterns) == 0 {
		return text, nil
	}
	sort.SliceStable(patterns, func(i, j int) bool { return patterns[i].size > patterns[j].size })
	// Each place tries only the patterns that start with its letter, in
	// any case, in the same order.
	byFirst := map[rune][]pattern{}
	for _, p := range patterns {
		r, _ := utf8.DecodeRuneInString(p.words[0])
		byFirst[foldKey(r)] = append(byFirst[foldKey(r)], p)
	}
	var b strings.Builder
	var spans []Span
	for i := 0; i < len(text); {
		r, _ := utf8.DecodeRuneInString(text[i:])
		matched := false
		for _, p := range byFirst[foldKey(r)] {
			if n := matchAt(text, i, p.words); n > 0 {
				if highlight {
					spans = append(spans, Span{Start: i, End: i + n})
				} else if p.term == "" {
					b.WriteString(text[i : i+n])
				} else {
					b.WriteString(p.term)
					n += leftOut(text[i+n:])
				}
				i += n
				matched = true
				break
			}
		}
		if !matched {
			_, n := utf8.DecodeRuneInString(text[i:])
			if !highlight {
				b.WriteString(text[i : i+n])
			}
			i += n
		}
	}
	if highlight {
		return text, spans
	}
	return b.String(), nil
}

// matchAt is the length in bytes of words matched at text[i:] (0 for
// none): the words in order, ignoring case, white space between them;
// a word boundary at either end that is Latin, and no mark after the
// last letter that makes it another ("राम" is not in "रामायण").
func matchAt(text string, i int, words []string) int {
	j := i
	for k, w := range words {
		if k > 0 {
			n := 0
			for j+n < len(text) {
				r, size := utf8.DecodeRuneInString(text[j+n:])
				if !unicode.IsSpace(r) {
					break
				}
				n += size
			}
			if n == 0 {
				return 0
			}
			j += n
		}
		n := prefixFold(text[j:], w)
		if n == 0 {
			return 0
		}
		j += n
	}
	first, _ := utf8.DecodeRuneInString(words[0])
	last, _ := utf8.DecodeLastRuneInString(words[len(words)-1])
	if before, _ := utf8.DecodeLastRuneInString(text[:i]); i > 0 && wordRune(first) && wordRune(before) {
		return 0
	}
	if after, _ := utf8.DecodeRuneInString(text[j+leftOut(text[j:]):]); unicode.IsMark(after) || wordRune(last) && wordRune(after) {
		return 0
	}
	return j - i
}

// leftOut is the length in bytes of the marks at the start of s that are
// often left out, such as a point of Arabic; not a nasal sign of Hindi,
// which can make another word ("मे", "में").
func leftOut(s string) int {
	return len(s) - len(strings.TrimLeftFunc(s, func(r rune) bool {
		return unicode.IsMark(r) && lang.OptionalSign(r) && !lang.WordMark(r)
	}))
}

// prefixFold is the length in bytes of the prefix of s equal to w,
// ignoring case (0 when s does not start so).
func prefixFold(s, w string) int {
	j := 0
	for _, wr := range w {
		if j >= len(s) {
			return 0
		}
		r, n := utf8.DecodeRuneInString(s[j:])
		if !foldEqual(r, wr) {
			return 0
		}
		j += n
	}
	return j
}

// foldKey is the same rune for every case of r (foldEqual): the least
// of them.
func foldKey(r rune) rune {
	k := r
	for f := unicode.SimpleFold(r); f != r; f = unicode.SimpleFold(f) {
		k = min(k, f)
	}
	return k
}

// foldEqual: a and b are the same letter, ignoring case.
func foldEqual(a, b rune) bool {
	for f := a; ; {
		if f == b {
			return true
		}
		if f = unicode.SimpleFold(f); f == a {
			return false
		}
	}
}

// wordRune: a letter, digit or mark of a script that separates its words
// with spaces (not Chinese, Japanese or Korean, whose aliases match
// anywhere).
func wordRune(r rune) bool {
	if !unicode.IsLetter(r) && !unicode.IsDigit(r) {
		return lang.WordMark(r)
	}
	return !unicode.In(r, unicode.Han, unicode.Hiragana, unicode.Katakana, unicode.Hangul)
}

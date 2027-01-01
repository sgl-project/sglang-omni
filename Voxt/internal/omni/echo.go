package omni

import (
	"context"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/lang"
)

// listMarks and sentenceEnds may stand between echoed dictionary terms;
// sentenceEnds also end the speech before an echoed tail.
const (
	listMarks    = ",，、;；/ \t\n　"
	sentenceEnds = "。.!！?？\n…"
)

// echoTail finds the context's terms Qwen3-ASR may have echoed at the
// end of a request's text (behavior.md 3.6a): after the last sentence (or
// as the whole text), one or more sentences made only of terms, with list
// or sentence marks between them. Speech that ends with a term does not
// match ("我们用 Omni。"): the term is not a sentence of its own. It
// returns where the echoed tail starts, its terms, and whether it is
// certainly an echo: at least two terms, in the context's order. cut < 0:
// none. A text the token budget cut off (cutOff) may end in a part of a
// term.
func echoTail(text string, terms []string, cutOff bool) (cut int, found []string, certain bool) {
	originalRunes := []rune(text)
	canonicalText, sourceEnds := lang.CanonicalChineseWithOffsets(text)
	rs := []rune(canonicalText)
	folded := make([]rune, len(rs))
	for i, r := range rs {
		folded[i] = foldRune(r)
	}
	keys := make([][]rune, len(terms))
	for i, t := range terms {
		for _, r := range lang.CanonicalChinese(t) {
			if !unicode.IsSpace(r) {
				keys[i] = append(keys[i], foldRune(r))
			}
		}
	}
	sepMarks := listMarks + sentenceEnds
	pos := skipBack(rs, len(rs), sepMarks)
	if cutOff {
		from := pos
		for from > 0 && !strings.ContainsRune(sepMarks, rs[from-1]) {
			from--
		}
		part := string(folded[from:pos])
		for _, k := range keys {
			if from > 0 && part != "" && len(part) < len(string(k)) && strings.HasPrefix(string(k), part) {
				pos = skipBack(rs, from, sepMarks)
				break
			}
		}
	}
	var idx []int // indexes in terms, from the end
	validCut, validCount := -1, 0
	for {
		best, bestStart := -1, 0
		for i, k := range keys {
			if s, ok := matchBack(folded, pos, k); ok && (best < 0 || len(k) > len(keys[best])) {
				best, bestStart = i, s
			}
		}
		if best < 0 {
			break
		}
		idx = append(idx, best)
		c := skipBack(rs, bestStart, " \t　")
		if c == 0 || strings.ContainsRune(sentenceEnds, rs[c-1]) {
			validCut, validCount = c, len(idx)
		}
		next := skipBack(rs, bestStart, sepMarks)
		if next == bestStart {
			break
		}
		pos = next
	}
	if validCount == 0 {
		return -1, nil, false
	}
	idx = idx[:validCount]
	certain = len(idx) >= 2
	found = make([]string, len(idx))
	for i, f := range idx {
		found[len(idx)-1-i] = terms[f]
		if i > 0 && f >= idx[i-1] { // read in order, the terms come as in the context
			certain = false
		}
	}
	if validCut == 0 {
		return 0, found, certain
	}
	originalEnd := len(originalRunes)
	if validCut-1 < len(sourceEnds) {
		originalEnd = sourceEnds[validCut-1]
	}
	return len(string(originalRunes[:originalEnd])), found, certain
}

// spokenTokens counts text's words: a Chinese, Japanese or Korean
// character each, a run of letters or digits of other scripts each;
// fillers (嗯, 呃, um…) do not count.
func spokenTokens(text string) int {
	n, word := 0, []rune{}
	flush := func() {
		if len(word) > 0 && !fillers[strings.ToLower(string(word))] {
			n++
		}
		word = word[:0]
	}
	for _, r := range text {
		switch {
		case !latinWord(r) && (unicode.IsLetter(r) || unicode.IsDigit(r)):
			flush()
			if !fillers[string(r)] {
				n++
			}
		case latinWord(r):
			word = append(word, r)
		default:
			flush()
		}
	}
	flush()
	return n
}

var fillers = map[string]bool{"嗯": true, "呃": true, "啊": true, "额": true, "唔": true, "哦": true, "噢": true, "呣": true,
	"um": true, "uh": true, "hmm": true, "mm": true, "ah": true, "er": true, "eh": true}

// foldRune folds case and full width.
func foldRune(r rune) rune {
	if r >= 0xFF01 && r <= 0xFF5E {
		r -= 0xFEE0
	}
	return unicode.ToLower(r)
}

// skipBack is i moved back over the runes in set.
func skipBack(rs []rune, i int, set string) int {
	for i > 0 && strings.ContainsRune(set, rs[i-1]) {
		i--
	}
	return i
}

// matchBack is where key starts when it ends at folded[end], spaces in
// the text skipped; a key that starts with a letter or digit must not be
// the end of a longer word.
func matchBack(folded []rune, end int, key []rune) (int, bool) {
	if len(key) == 0 {
		return 0, false
	}
	i := end
	for k := len(key) - 1; k >= 0; k-- {
		for i > 0 && unicode.IsSpace(folded[i-1]) && k < len(key)-1 {
			i--
		}
		if i == 0 || folded[i-1] != key[k] {
			return 0, false
		}
		i--
	}
	if i > 0 && latinWord(key[0]) && latinWord(folded[i-1]) {
		return 0, false
	}
	return i, true
}

func latinWord(r rune) bool { return r < 0x2E80 && (unicode.IsLetter(r) || unicode.IsDigit(r)) }

// echoKey folds the text and drops the marks that separate context terms.
func echoKey(s string) string {
	return strings.Map(func(r rune) rune {
		if unicode.IsSpace(r) || strings.ContainsRune(listMarks+sentenceEnds, r) {
			return -1
		}
		return foldRune(r)
	}, lang.CanonicalChinese(s))
}

// wholeEcho finds a whole sentence or long segment of the text that matches
// the free-text context. Short ASCII words and very short dictionary words
// are handled separately: they are not enough to trigger a second listen.
func wholeEcho(text, context string, terms []string) ([]string, bool) {
	want := echoKey(text)
	if want == "" {
		return nil, false
	}
	runes := utf8.RuneCountInString(strings.TrimSpace(text))
	hasCJK := false
	for _, r := range text {
		if r >= 0x2E80 {
			hasCJK = true
			break
		}
	}
	if runes < 4 || runes < 12 && !hasCJK {
		return nil, false
	}
	key := echoKey(context)
	if key == "" {
		return nil, false
	}
	if want == key || strings.Contains(key, want) {
		return []string{context}, true
	}
	// A real sentence inside the result can match the context anywhere in
	// the text, not just at its end.
	rest := text
	for rest != "" {
		sentence := rest
		if i := strings.IndexAny(rest, sentenceEnds); i >= 0 {
			sentence = rest[:i]
			_, size := utf8.DecodeRuneInString(rest[i:])
			rest = rest[i+size:]
		} else {
			rest = ""
		}
		sentenceKey := echoKey(sentence)
		if len([]rune(sentenceKey)) >= 12 && strings.Contains(key, sentenceKey) {
			return []string{context}, true
		}
	}
	return nil, false
}

// trimEcho is a request's text without the context's terms echoed at
// its end (echoTail; cutOff: the token budget ended the text). The
// evidence is the same audio recognised without the context (plain):
//   - when plain writes one of the matched terms more often than the
//     text before them does (the speech has it), the sentence starting
//     the tail stays and any echoed term sentences after it are checked
//     against the same plain recognition;
//   - a certain echo goes otherwise (also when plain fails);
//   - one that may be speech goes when plain holds fewer words than the
//     text before the terms and half of theirs (it heard nothing more),
//     or when the voice activity model finds no speech in the audio.
func (a *ASR) trimEcho(ctx context.Context, l *lease, req finalRequest, text string, cutOff bool, terms []string) (string, error) {
	var cut int
	var found []string
	var certain bool
	whole := false
	if f, ok := wholeEcho(text, req.prompt, terms); ok {
		cut, found, certain, whole = 0, f, false, true
	} else {
		cut, found, certain = echoTail(text, terms, cutOff)
	}
	if cut < 0 {
		return text, nil
	}
	plainReq := req
	plainReq.context = ""
	if whole {
		plainReq.language = ""
		plainReq.prompt = ""
	}
	plainReq.known = prior{}
	plain, err := transcribe(ctx, l, plainReq, a.rt.cfg.StallTimeout)
	if whole {
		if err != nil {
			if a.noSpeech(ctx, req.pcm) {
				return "", nil
			}
			return "", err
		}
		// The plain re-listen is the answer for a suspicious whole text:
		// empty means silence, and a real speaker's words survive.
		a.rt.logf("info", "%s: dropped a suspicious context echo", a.spec.ID)
		return strings.TrimSpace(plain.text), nil
	}
	noSpeechChecked, silent := false, false
	isSilent := func() bool {
		if !noSpeechChecked {
			noSpeechChecked = true
			silent = a.noSpeech(ctx, req.pcm)
		}
		return silent
	}
	for {
		kept := strings.TrimSpace(text[:cut])
		drop := certain
		heard := err == nil && heardAgain(plain.text, kept, found)
		switch {
		case err != nil:
		case heard:
			drop = false
		case !certain:
			said := 0
			for _, f := range found {
				said += spokenTokens(f)
			}
			drop = 2*spokenTokens(plain.text) < 2*spokenTokens(kept)+said || isSilent()
		}
		if drop {
			a.rt.logf("info", "%s: dropped %d dictionary terms the model echoed after the speech", a.spec.ID, len(found))
			return kept, nil
		}
		if !heard {
			return text, nil
		}
		next := nextSentence(text, cut)
		if next <= cut || next >= len(text) {
			return text, nil
		}
		relCut, relFound, relCertain := echoTail(text[next:], terms, cutOff)
		if relCut < 0 {
			return text, nil
		}
		cut, found, certain = next+relCut, relFound, relCertain
	}
}

// nextSentence returns the byte offset after the sentence that starts at
// or after from (len(text) when none follows).
func nextSentence(text string, from int) int {
	rest := text[from:]
	offset := from
	for len(rest) > 0 {
		r, size := utf8.DecodeRuneInString(rest)
		if !strings.ContainsRune(sentenceEnds+" \t　", r) {
			break
		}
		rest = rest[size:]
		offset += size
	}
	for len(rest) > 0 {
		r, size := utf8.DecodeRuneInString(rest)
		rest = rest[size:]
		offset += size
		if r == '.' && len(rest) > 0 {
			nextR, _ := utf8.DecodeRuneInString(rest)
			if latinWord(nextR) {
				continue
			}
		}
		if strings.ContainsRune(sentenceEnds, r) {
			for len(rest) > 0 {
				r, size = utf8.DecodeRuneInString(rest)
				if !strings.ContainsRune(sentenceEnds, r) {
					break
				}
				rest = rest[size:]
				offset += size
			}
			return offset
		}
	}
	return len(text)
}

// heardAgain says whether plain writes one of terms more often than kept
// does (ignoring case and spaces).
func heardAgain(plain, kept string, terms []string) bool {
	fold := func(s string) string {
		return strings.Map(func(r rune) rune {
			if unicode.IsSpace(r) {
				return -1
			}
			return foldRune(r)
		}, lang.CanonicalChinese(s))
	}
	p, k := fold(plain), fold(kept)
	for _, t := range terms {
		if f := fold(t); f != "" && strings.Count(p, f) > strings.Count(k, f) {
			return true
		}
	}
	return false
}

// noSpeech says whether the voice activity model that comes with the
// speech model finds no speech in pcm (false without one, or when it
// fails).
func (a *ASR) noSpeech(ctx context.Context, pcm []byte) bool {
	if a.vad == nil {
		return false
	}
	segs, err := a.vad.Speech(ctx, pcm, sampleRate)
	return err == nil && len(segs) == 0
}

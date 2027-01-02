package omni

import (
	"context"
	"slices"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/lang"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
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
	idx, cuts := termsAtEnd(text, terms, cutOff)
	validCut, validCount := -1, 0
	for i, c := range cuts {
		if r, _ := utf8.DecodeLastRuneInString(text[:c]); c == 0 || strings.ContainsRune(sentenceEnds, r) {
			validCut, validCount = c, i+1
		}
	}
	if validCount == 0 {
		return -1, nil, false
	}
	idx = idx[:validCount]
	return validCut, termsOf(idx, terms), len(idx) >= 2 && ordered(idx) == len(idx)
}

// termsAtEnd is the terms text ends with, from the last one back, with only
// list or sentence marks between them: their indexes in terms, and where each
// starts in text (spaces before it included).
func termsAtEnd(text string, terms []string, cutOff bool) (idx, cuts []int) {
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
	for {
		best, bestStart := -1, 0
		for i, k := range keys {
			if s, ok := matchBack(folded, pos, k); ok && (best < 0 || len(k) > len(keys[best])) {
				best, bestStart = i, s
			}
		}
		if best < 0 {
			return idx, cuts
		}
		cut := 0
		if c := skipBack(rs, bestStart, " \t　"); c > 0 {
			end := len(originalRunes)
			if c-1 < len(sourceEnds) {
				end = sourceEnds[c-1]
			}
			cut = len(string(originalRunes[:end]))
		}
		idx, cuts = append(idx, best), append(cuts, cut)
		next := skipBack(rs, bestStart, sepMarks)
		if next == bestStart {
			return idx, cuts
		}
		pos = next
	}
}

// ordered is how many of idx, from its start, come in the order of the context
// when read from the last one: the run at the end of the text.
func ordered(idx []int) int {
	n := min(1, len(idx))
	for n < len(idx) && idx[n] < idx[n-1] {
		n++
	}
	return n
}

// sentOrder is how many of idx, read from the last one back, come in the order
// of the context with its terms reversed.
func sentOrder(idx []int) int {
	n := min(1, len(idx))
	for n < len(idx) && idx[n] > idx[n-1] {
		n++
	}
	return n
}

func termsOf(idx []int, terms []string) []string {
	found := make([]string, len(idx))
	for i, f := range idx {
		found[len(idx)-1-i] = terms[f]
	}
	return found
}

// spokenTokens counts text's words (spokenWords).
func spokenTokens(text string) int { return len(spokenWords(text)) }

// spokenWords is text's words, folded: a Chinese, Japanese or Korean
// character each, a run of letters or digits of other scripts each;
// fillers (嗯, 呃, um…) are left out.
func spokenWords(text string) []string {
	var words []string
	var word []rune
	add := func(w string) {
		if w != "" && !fillers[w] {
			words = append(words, w)
		}
	}
	for _, r := range lang.CanonicalChinese(text) {
		r = foldRune(r)
		if latinWord(r) {
			word = append(word, r)
			continue
		}
		add(string(word))
		word = word[:0]
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			add(string(r))
		}
	}
	add(string(word))
	return words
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

// foldText is text in one Chinese script, folded and without spaces.
func foldText(text string) string {
	return strings.Map(func(r rune) rune {
		if unicode.IsSpace(r) {
			return -1
		}
		return foldRune(r)
	}, lang.CanonicalChinese(text))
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

const (
	// echoRun is how many terms in a row, in the context's order, at the end of
	// a text are taken for a possible echo wherever they start.
	echoRun = 3
	// speechHanzi is how many more Chinese characters beside the terms another
	// recognition needs to show that an echo took the place of speech. Letters
	// do not count: a name spelled out without the context has more of them.
	speechHanzi = 4
	// nameHanzi is what a name that is written in Chinese without the context
	// can add to that.
	nameHanzi = 3
)

// contextWords is the fewest words a sentence needs to be taken for one of
// the context. A shorter one ("SGLive。") is as likely a command.
const contextWords = 4

// fromContext finds the sentences of text that stand word for word in the
// context sent with the audio, where nothing else shows whether the user said
// them, from fewest words up. Sentences made only of dictionary terms are
// echoTail's.
func fromContext(sentences []string, sent string, terms []string, cutOff bool, fewest int) []bool {
	all := " " + strings.Join(spokenWords(sent), " ")
	found := make([]bool, len(sentences))
	for i, s := range sentences {
		words := spokenWords(s)
		if len(words) < fewest || !strings.Contains(all, " "+strings.Join(words, " ")) {
			continue
		}
		cut, _, _ := echoTail(s, terms, cutOff && i == len(sentences)-1)
		found[i] = cut != 0
	}
	return found
}

// dropUnheard is sentences without the suspected ones that plain, the same
// audio recognised without the context, does not have. A sentence is heard
// when plain shares a quarter of its letters beyond what the other sentences
// account for: at most 8 % for noise and at least 29 % for a sentence read
// aloud (#5645), and a word misheard without the context ("打开油箱" for
// "打开邮箱") keeps the better text.
func dropUnheard(sentences []string, suspected []bool, plain string) []string {
	heard := spokenWords(plain)
	kept := slices.Clone(sentences)
	for i, s := range sentences {
		if !suspected[i] {
			continue
		}
		with := sharedLetters(spokenWords(strings.Join(kept, " ")), heard)
		kept[i] = ""
		without := sharedLetters(spokenWords(strings.Join(kept, " ")), heard)
		if 4*(with-without) >= letters(spokenWords(s)) {
			kept[i] = s
		}
	}
	return kept
}

func letters(words []string) int { return utf8.RuneCountInString(strings.Join(words, "")) }

// sharedLetters counts the letters of the words a and b have in common, in
// order.
func sharedLetters(a, b []string) int {
	row := make([]int, len(b)+1)
	for _, w := range a {
		diagonal := 0
		for j, v := range b {
			above := row[j+1]
			if w == v {
				row[j+1] = max(above, diagonal+utf8.RuneCountInString(w))
			} else {
				row[j+1] = max(above, row[j])
			}
			diagonal = above
		}
	}
	return row[len(b)]
}

// trimEcho is a request's text without what the model echoed of the context:
// whole sentences of it anywhere (fromContext), then the dictionary's terms at
// the end (trimTerms). The evidence for both is one more recognition of the
// same audio without the context, made only when the text looks like an echo.
// When the echo took the place of speech (that recognition has at least
// contextWords words and letters more than what is left), the text is that recognition's.
// The error is the recognition's, when nothing else is left and the audio may
// have speech.
func (a *ASR) trimEcho(ctx context.Context, l *lease, req finalRequest, text string, cutOff bool, terms []string) (string, error) {
	listen := sync.OnceValues(func() (string, error) {
		plainReq := req
		plainReq.context = ""
		// The session's text and position come from the request that echoed.
		plainReq.known, plainReq.pieceEnd, plainReq.preview = prior{}, 0, false
		r, err := transcribe(ctx, l, plainReq, a.rt.cfg.StallTimeout)
		return a.plainText(r.text), err
	})
	reordered := func() (string, error) {
		next := req
		list := strings.Join(terms, "\n")
		turned := slices.Clone(terms)
		slices.Reverse(turned)
		next.context = strings.TrimSuffix(req.context, list) + strings.Join(turned, "\n")
		next.known, next.pieceEnd, next.preview = prior{}, 0, false
		r, err := transcribe(ctx, l, next, a.rt.cfg.StallTimeout)
		return a.plainText(r.text), err
	}
	silent := sync.OnceValue(func() bool {
		vadContext, cancel := context.WithTimeout(ctx, vad.ModelTimeout)
		defer cancel()
		return a.noSpeech(vadContext, req.pcm)
	})
	var sentences []string
	for at := 0; at < len(text); {
		next := nextSentence(text, at)
		sentences = append(sentences, text[at:next])
		at = next
	}
	suspected := fromContext(sentences, req.context, terms, cutOff, contextWords)
	if !slices.Contains(suspected, true) {
		return a.trimTerms(text, cutOff, terms, reordered, listen, silent), nil
	}
	plain, err := listen()
	if ctx.Err() != nil {
		return "", err
	}
	left := dropUnheard(sentences, suspected, plain)
	if slices.Equal(left, sentences) {
		return a.trimTerms(text, cutOff, terms, reordered, listen, silent), nil
	}
	a.rt.logf("info", "%s: dropped sentences the model echoed from its context", a.spec.ID)
	// The model echoed: the context's shorter sentences are no commands here.
	left = dropUnheard(left, fromContext(left, req.context, terms, cutOff, 1), plain)
	kept := a.trimTerms(strings.TrimSpace(strings.Join(left, "")), cutOff, terms, reordered, listen, silent)
	if was, heard := spokenWords(kept), spokenWords(plain); len(was) > 0 {
		// A name spelled out without the context has more words, not more letters.
		if min(len(heard)-len(was), letters(heard)-letters(was)) < contextWords || silent() {
			return kept, nil
		}
	}
	if silent() {
		return "", nil
	}
	if err != nil || spokenTokens(plain) == 0 {
		return "", err
	}
	return plain, nil
}

// trimTerms is text without the dictionary's terms echoed at its end
// (echoTail; cutOff: the token budget ended the text). The evidence is the
// same audio recognised without the context (plain):
//   - when plain writes one of the matched terms more often than the
//     text before them does (the speech has it), the sentence starting
//     the tail stays and any echoed term sentences after it are checked
//     against the same plain recognition;
//   - a certain echo goes otherwise (also when plain fails);
//   - one that may be speech goes when plain holds fewer words than the
//     text before the terms and half of theirs (it heard nothing more),
//     or when the voice activity model finds no speech in the audio.
//
// Before that, echoRun terms or more in the context's order get a recognition of
// their own (spokenInstead): after a comma nothing else tells an echo from a
// list, and the echo can stand in the place of speech.
func (a *ASR) trimTerms(text string, cutOff bool, terms []string, reordered, listen func() (string, error), silent func() bool) string {
	said, isList := a.spokenInstead(text, cutOff, terms, reordered, listen, silent)
	if said != "" {
		a.rt.logf("info", "%s: dropped dictionary terms the model echoed in the place of speech", a.spec.ID)
		return said
	} else if isList {
		return text
	}
	cut, found, certain := echoTail(text, terms, cutOff)
	if cut < 0 {
		return text
	}
	plain, err := listen()
	for {
		kept := strings.TrimSpace(text[:cut])
		drop := certain
		heard := err == nil && heardAgain(plain, kept, found)
		switch {
		case err != nil:
		case heard:
			drop = false
		case !certain:
			said := 0
			for _, f := range found {
				said += spokenTokens(f)
			}
			drop = 2*spokenTokens(plain) < 2*spokenTokens(kept)+said || silent()
		}
		if drop {
			a.rt.logf("info", "%s: dropped %d dictionary terms the model echoed after the speech", a.spec.ID, len(found))
			return kept
		}
		if !heard {
			return text
		}
		next := nextSentence(text, cut)
		if next <= cut || next >= len(text) {
			return text
		}
		relCut, relFound, relCertain := echoTail(text[next:], terms, cutOff)
		if relCut < 0 {
			return text
		}
		cut, found, certain = next+relCut, relFound, relCertain
	}
}

// spokenInstead is what the speech has where text ends with a run of echoRun
// terms or more, "" when the run is not shown to be in the place of speech.
// The model hears the same audio with the terms in the reverse order, as an echo
// copies what it is sent. When that ends with such a run as well, it is an echo
// only if the run has the order that was sent: then the model hears the audio
// without the context. A run in any other order is what the audio says, and the
// text stays. It stays as well when this recognition fails: words are never
// replaced on less than that. isList: the user said the names.
func (a *ASR) spokenInstead(text string, cutOff bool, terms []string, reordered, listen func() (string, error), silent func() bool) (said string, isList bool) {
	idx, cuts := termsAtEnd(text, terms, cutOff)
	// A name that the user said can stand right before the echo.
	n := ordered(idx)
	if n < echoRun {
		return "", false
	}
	idx, cuts = idx[:n], cuts[:n]
	other, err := reordered()
	if err != nil {
		return "", true
	}
	if again, _ := termsAtEnd(other, terms, false); len(again) >= echoRun {
		if sentOrder(again) < echoRun {
			return "", !silent()
		}
		if other, err = listen(); err != nil {
			return "", false
		}
	}
	isOnlyTerms := cuts[len(cuts)-1] == 0
	if silent() || isOnlyTerms && a.vad == nil && !spelledOut(other, termsOf(idx, terms)) {
		return "", false
	}
	isList = spelledOut(other, termsOf(idx, terms))
	wanted := speechHanzi
	if isList {
		wanted += nameHanzi * len(idx)
	}
	if hanziBeside(other, terms)-hanziBeside(text, terms) >= wanted {
		return other, false
	}
	return "", isList
}

// hanziBeside counts text's Chinese characters that are not in one of terms.
func hanziBeside(text string, terms []string) int {
	rest := foldText(text)
	byLength := slices.Clone(terms)
	slices.SortStableFunc(byLength, func(a, b string) int { return len(b) - len(a) })
	for _, t := range byLength {
		if f := foldText(t); f != "" {
			rest = strings.ReplaceAll(rest, f, " ")
		}
	}
	n := 0
	for _, r := range rest {
		if unicode.Is(unicode.Han, r) {
			n++
		}
	}
	return n
}

// spelledOut says whether plain has the letters of names, which the model
// writes as "S G 浪" or "V L L M" without the context.
func spelledOut(plain string, names []string) bool {
	split := func(s string) []string { return strings.Split(strings.Join(spokenWords(s), ""), "") }
	wanted, heard := split(strings.Join(names, " ")), split(plain)
	return 2*sharedLetters(wanted, heard) >= max(len(wanted), len(heard))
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
	p, k := foldText(plain), foldText(kept)
	for _, t := range terms {
		if f := foldText(t); f != "" && strings.Count(p, f) > strings.Count(k, f) {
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

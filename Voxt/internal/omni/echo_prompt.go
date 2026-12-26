package omni

import (
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/lang"
)

// promptEchoMin is the fewest words of the Speech context that are taken
// for the model's echo of it. Contexts shorter than this are skipped:
// a short context of names ("Voxt") is easily misheard without the
// context ("Vox.", "Walks."), and the echoes measured are longer — the
// whole context, or its second half (#5558).
const promptEchoMin = 5

type promptSentence struct {
	start int
	words []string
}

// trimPrompt is text without the Speech context the model wrote at its
// end (promptTail; cutOff: the token budget ended the text). Told the
// language, Qwen3-ASR writes its context for a sound that is not speech
// (a notification chime, a door, typing) and for a fragment of speech
// too short to recognise, and the check before the request (speechFree)
// passes such audio so as not to lose a short word (behavior.md 3.6c,
// #5558). The unconfirmed trailing sentences go (when they hold at least
// promptEchoMin words):
//   - when Skip silence is on (SkipSpeechFree) and the voice activity
//     model, at its own tuning, finds no speech in the audio: nobody said
//     five words of the context in it;
//   - otherwise each candidate sentence is checked in order against the
//     same audio recognised without the context (plain), after aligning
//     and excluding kept and earlier confirmed sentences. Sentences plain
//     heard (at least a quarter of their letters, sentenceHeard) stay,
//     and any unconfirmed tail of at least promptEchoMin words goes.
//
// They stay when that second request fails.
func (a *ASR) trimPrompt(look *secondLook, text string, cutOff bool, prompt string) string {
	cut, sentences := promptTail(text, prompt, cutOff)
	if cut < 0 {
		return text
	}
	kept := strings.TrimSpace(text[:cut])
	if a.spec.ASR.SkipSpeechFree && look.noSpeech() {
		a.rt.logf("info", "%s: dropped the speech context the model wrote for audio without speech", a.spec.ID)
		return kept
	}
	plain, err := look.text()
	if err != nil {
		return text
	}
	plainWords := echoWords(plain)
	_, pos := alignWords(echoWords(kept), plainWords, 2)
	lastHeard := -1
	for i, s := range sentences {
		if len(s.words) == 0 {
			continue
		}
		if heard, end := sentenceHeard(s.words, plainWords[pos:]); heard {
			lastHeard = i
			pos += end
		}
	}
	dropFrom := lastHeard + 1
	droppedWords := 0
	for _, s := range sentences[dropFrom:] {
		droppedWords += len(s.words)
	}
	if droppedWords < promptEchoMin {
		return text
	}
	a.rt.logf("info", "%s: dropped the speech context the model wrote for audio that does not say it", a.spec.ID)
	return strings.TrimSpace(text[:sentences[dropFrom].start])
}

// promptTail finds the Speech context Qwen3-ASR may have written at the
// end of a request's text: after the last sentence (or as the whole
// text), one or more sentences each made only of the context's words in
// the context's order, with at least promptEchoMin words between them
// (and at least promptEchoMin words in the context itself). Case, width,
// punctuation and the Chinese script do not count: the model writes
// "SGLang, Omni" for "SGLang Omni". It may write a part of the context
// (the fast model its second half) or the context several times. A text
// the token budget cut off (cutOff) may end in a part of a word. It
// returns where the sentences start and each sentence in order;
// cut < 0: none.
func promptTail(text, prompt string, cutOff bool) (cut int, sentences []promptSentence) {
	context := echoWords(prompt)
	if len(context) < promptEchoMin {
		return -1, nil
	}
	starts := sentenceStarts(text)
	end := len(text)
	wordCount := 0
	for i := len(starts) - 1; i >= 0; i-- {
		words := echoWords(text[starts[i]:end])
		if !inOrder(words, context, cutOff && end == len(text)) {
			break
		}
		sentences = append(sentences, promptSentence{start: starts[i], words: words})
		wordCount += len(words)
		end = starts[i]
	}
	if wordCount < promptEchoMin {
		return -1, nil
	}
	slices.Reverse(sentences)
	return end, sentences
}

// sentenceStarts are the byte offsets at which text's sentences start
// (nextSentence).
func sentenceStarts(text string) []int {
	var starts []int
	for at := 0; at < len(text); {
		starts = append(starts, at)
		next := nextSentence(text, at)
		if next <= at {
			break
		}
		at = next
	}
	return starts
}

// echoWords are text's words for comparing it with the context: a
// Chinese, Japanese or Korean character each, a run of other letters or
// digits each, in one case, width and Chinese script.
func echoWords(text string) []string {
	var out []string
	var word []rune
	flush := func() {
		if len(word) > 0 {
			out = append(out, string(word))
			word = word[:0]
		}
	}
	for _, r := range lang.CanonicalChinese(text) {
		r = foldRune(r)
		switch {
		case latinWord(r):
			word = append(word, r)
		case unicode.IsLetter(r) || unicode.IsDigit(r):
			flush()
			out = append(out, string(r))
		default:
			flush()
		}
	}
	flush()
	return out
}

// inOrder says whether words are among of, in its order; with partial,
// the last of them may be the start of one of of's (the budget cut it).
func inOrder(words, of []string, partial bool) bool {
	at := 0
	for i, w := range words {
		last := partial && i == len(words)-1
		for at < len(of) && of[at] != w && !(last && strings.HasPrefix(of[at], w)) {
			at++
		}
		if at == len(of) {
			return false
		}
		at++
	}
	return true
}

// saidToo says whether plain, the same audio recognised without the
// context, wrote at least a quarter of said, by letters, after excluding
// the aligned kept prefix. Measured (#5558): for audio that does not say
// the context plain wrote 8% of it at most (`Oh.`, a sentence of its
// own); for the context read aloud, also 50 dB down, 29% or more.
func saidToo(said []string, plain, kept string) bool {
	plainWords := echoWords(plain)
	_, pos := alignWords(echoWords(kept), plainWords, 2)
	heard, _ := sentenceHeard(said, plainWords[pos:])
	return heard
}

// sentenceHeard says whether plainWords corroborate at least a quarter
// of said by letters, returning the word index in plainWords just after
// the aligned match.
func sentenceHeard(said, plainWords []string) (bool, int) {
	total := 0
	for _, w := range said {
		total += utf8.RuneCountInString(w)
	}
	if total == 0 {
		return false, 0
	}
	matched, end := alignWords(said, plainWords, 4)
	return 4*matched >= total, end
}

// matchWordSpan matches w against one or more whole words starting at
// plainWords[j] (without the context the model may spell a name apart:
// "SG Lang", "M. L. X.").
func matchWordSpan(plainWords []string, j int, w string) (int, bool) {
	if plainWords[j] == w {
		return j + 1, true
	}
	if !strings.HasPrefix(w, plainWords[j]) {
		return 0, false
	}
	rest := w[len(plainWords[j]):]
	for k := j + 1; k < len(plainWords); k++ {
		if !strings.HasPrefix(rest, plainWords[k]) {
			return 0, false
		}
		rest = rest[len(plainWords[k]):]
		if rest == "" {
			return k + 1, true
		}
	}
	return 0, false
}

// alignWords aligns words against a prefix of plainWords using whole-word
// or multi-word-span matches, returning the matched letter count and the
// index in plainWords just after that aligned prefix. Each matched rune
// scores +matchWeight and each skipped rune in plainWords scores -1:
// matchWeight 2 keeps kept's prefix alignment local (an unmatched tail
// word does not jump across the next sentence), while matchWeight 4 lets
// a 25% sentence match outscore skipping it.
func alignWords(words, plainWords []string, matchWeight int) (matched, end int) {
	if len(words) == 0 || len(plainWords) == 0 {
		return 0, 0
	}
	type cell struct {
		score   int
		matched int
	}
	better := func(a, b cell) bool {
		return a.score > b.score || (a.score == b.score && a.matched > b.matched)
	}
	plainRunes := make([]int, len(plainWords))
	for j, pw := range plainWords {
		plainRunes[j] = utf8.RuneCountInString(pw)
	}
	prev := make([]cell, len(plainWords)+1)
	for j, r := range plainRunes {
		prev[j+1] = cell{score: prev[j].score - r}
	}
	curr := make([]cell, len(plainWords)+1)
	for _, w := range words {
		copy(curr, prev)
		wr := utf8.RuneCountInString(w)
		for j := range plainWords {
			k, ok := matchWordSpan(plainWords, j, w)
			if !ok {
				continue
			}
			cand := cell{
				score:   prev[j].score + matchWeight*wr,
				matched: prev[j].matched + wr,
			}
			if better(cand, curr[k]) {
				curr[k] = cand
			}
		}
		for j, r := range plainRunes {
			cand := cell{score: curr[j].score - r, matched: curr[j].matched}
			if better(cand, curr[j+1]) {
				curr[j+1] = cand
			}
		}
		prev, curr = curr, prev
	}
	best := 0
	for j := 1; j < len(prev); j++ {
		if better(prev[j], prev[best]) {
			best = j
		}
	}
	return prev[best].matched, best
}

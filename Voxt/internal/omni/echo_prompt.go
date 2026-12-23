package omni

import (
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/lang"
)

// promptEchoMin is the fewest words of the Speech context that are taken
// for the model's echo of it (all of a shorter context's). The echoes
// measured are longer: the whole context, or its second half (#5558).
// With fewer, a short spoken list of the context's names is a candidate
// ("SGLang, Voxt, MLX."), and those are the words the model cannot spell
// when it is asked again without the context.
const promptEchoMin = 5

// trimPrompt is text without the Speech context the model wrote at its
// end (promptTail; cutOff: the token budget ended the text). Told the
// language, Qwen3-ASR writes its context for a sound that is not speech
// (a notification chime, a door, typing) and for a fragment of speech
// too short to recognise, and the check before the request (speechFree)
// passes such audio so as not to lose a short word (behavior.md 3.6c,
// #5558). The sentences go:
//   - when the voice activity model, at its own tuning, finds no speech
//     in the audio: nobody said five words of the context in it;
//   - otherwise when the same audio recognised without the context wrote
//     less than a quarter of them (saidToo). It writes them too when
//     they were said.
//
// They stay when that second request fails.
func (a *ASR) trimPrompt(look *secondLook, text string, cutOff bool, prompt string) string {
	cut, said := promptTail(text, prompt, cutOff)
	if cut < 0 {
		return text
	}
	kept := strings.TrimSpace(text[:cut])
	if look.noSpeech() {
		a.rt.logf("info", "%s: dropped the speech context the model wrote for audio without speech", a.spec.ID)
		return kept
	}
	plain, err := look.text()
	if err != nil || saidToo(said, plain, kept) {
		return text
	}
	a.rt.logf("info", "%s: dropped the speech context the model wrote for audio that does not say it", a.spec.ID)
	return kept
}

// promptTail finds the Speech context Qwen3-ASR may have written at the
// end of a request's text: after the last sentence (or as the whole
// text), one or more sentences each made only of the context's words in
// the context's order, with promptEchoMin words between them. Case,
// width, punctuation and the Chinese script do not count: the model
// writes "SGLang, Omni" for "SGLang Omni". It may write a part of the
// context (the fast model its second half) or the context several times.
// A text the token budget cut off (cutOff) may end in a part of a word.
// It returns where the sentences start and their words; cut < 0: none.
func promptTail(text, prompt string, cutOff bool) (cut int, said []string) {
	context := echoWords(prompt)
	if len(context) == 0 {
		return -1, nil
	}
	starts := sentenceStarts(text)
	end := len(text)
	for i := len(starts) - 1; i >= 0; i-- {
		words := echoWords(text[starts[i]:end])
		if !inOrder(words, context, cutOff && end == len(text)) {
			break
		}
		said, end = append(words, said...), starts[i]
	}
	if len(said) < min(promptEchoMin, len(context)) {
		return -1, nil
	}
	return end, said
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
// context, wrote at least a quarter of said, by letters: each word in
// said's order, as a word of its own or as a run of plain's letters
// (without the context the model spells a name apart: "SG Lang",
// "M. L. X."). kept is the text before said: that much of plain's start
// stands for it and does not count. Measured (#5558): for audio that does
// not say the context plain wrote 8% of it at most (`Oh.`, a sentence of
// its own); for the context read aloud, also 50 dB down, 29% or more.
func saidToo(said []string, plain, kept string) bool {
	letters := []rune(strings.Join(echoWords(plain), ""))
	skip := utf8.RuneCountInString(strings.Join(echoWords(kept), "")) * 3 / 4
	rest := string(letters[min(skip, len(letters)):])
	found, total := 0, 0
	for _, w := range said {
		n := utf8.RuneCountInString(w)
		total += n
		if i := strings.Index(rest, w); i >= 0 {
			found += n
			rest = rest[i+len(w):]
		}
	}
	return 4*found >= total
}

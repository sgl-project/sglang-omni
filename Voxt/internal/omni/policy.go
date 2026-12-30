package omni

import (
	"bytes"
	"math"
	"regexp"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/lang"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

// sampleRate is the runtime's (and VoxtNew's) audio rate.
const sampleRate = 16000

// tokenBudget is a Final request's budget of new tokens for its audio of d
// (Voxt's postStopFinalMaxTokens, of a whole recording).
func (t *ASRTuning) tokenBudget(d time.Duration) int {
	if t.TokensPerSecond == 0 {
		return t.MaxTokens
	}
	n := int(math.Ceil(max(d.Seconds(), 0)*t.TokensPerSecond)) + t.ExtraTokens
	return min(max(n, t.MinTokens), t.MaxTokens)
}

// languageHint is what the model gets for the language code code ("zh",
// "zh-Hans", "en-US"): the model's own code when it knows the language,
// else "" (it detects). Voxt's Qwen3-ASR policy: the user's main
// language is always the hint when the model has it.
func (s Spec) languageHint(code string) string {
	if strings.TrimSpace(code) == "" {
		return ""
	}
	c, ok := lang.Match(s.Languages, code)
	if !ok {
		return ""
	}
	if s.ASR != nil {
		if k, ok := s.ASR.HintKeys[c]; ok {
			return k
		}
	}
	return c
}

// bias is a Final request's context and the dictionary's terms in it.
type bias struct {
	context  string
	terms    []string
	hotwords []string
}

// contextBias is the Final's context: prompt (free text), then the
// dictionary's terms one per line in the order given (the most recently
// changed first), at most t.ContextTerms terms and t.ContextChars
// characters (Voxt's asrPromptTermsText; a first term over the limit is
// kept alone). A model without a context gets its Instruction only.
func (t *ASRTuning) contextBias(hints []string, prompt string) bias {
	if t.ContextTerms == 0 {
		return bias{context: t.Instruction}
	}
	var terms []string
	seen := map[string]bool{}
	chars := 0
	for _, h := range hints {
		h = strings.Join(strings.Fields(h), " ")
		key := strings.ToLower(h)
		if h == "" || seen[key] {
			continue
		}
		next := chars + utf8.RuneCountInString(h)
		if len(terms) > 0 {
			next++
		}
		if len(terms) > 0 && next > t.ContextChars {
			break
		}
		seen[key] = true
		terms = append(terms, h)
		chars = next
		if len(terms) >= t.ContextTerms || chars >= t.ContextChars {
			break
		}
	}
	if t.Hotwords {
		return bias{context: t.Instruction, hotwords: terms}
	}
	parts := []string{}
	if p := strings.TrimSpace(prompt); p != "" {
		parts = append(parts, p)
	}
	if len(terms) > 0 {
		parts = append(parts, strings.Join(terms, "\n"))
	}
	return bias{context: strings.Join(parts, "\n"), terms: terms}
}

// chunk is a piece of a recording for one Final request.
type chunk struct {
	pcm    []byte
	offset time.Duration
}

const whisperWindowBytes = 30 * sampleRate * 2

// trimWhisperSilenceTail drops fully zero windows after the last window
// with audio. Whisper can hallucinate words from an all-padding window.
func trimWhisperSilenceTail(chunks []chunk) []chunk {
	for {
		tail := &chunks[len(chunks)-1]
		audioBytes := len(bytes.TrimRight(tail.pcm, "\x00"))
		if audioBytes == 0 && len(chunks) > 1 {
			chunks = chunks[:len(chunks)-1]
			continue
		}
		windows := max(1, (audioBytes+whisperWindowBytes-1)/whisperWindowBytes)
		tail.pcm = tail.pcm[:min(len(tail.pcm), windows*whisperWindowBytes)]
		return chunks
	}
}

// packWhisperChunks puts the quiet cuts on the runtime's 30 s window
// boundaries so that a batch decodes the same audio as separate requests.
func packWhisperChunks(chunks []chunk) ([]byte, []int) {
	const maxBatchWindows = 4
	var counts []int
	windows := 0
	for _, chunk := range chunks {
		count := (len(chunk.pcm) + whisperWindowBytes - 1) / whisperWindowBytes
		if windows+count > maxBatchWindows {
			break
		}
		windows += count
		counts = append(counts, count)
	}
	if len(counts) < 2 {
		return nil, nil
	}
	pcm := make([]byte, windows*whisperWindowBytes)
	offset := 0
	for i, count := range counts {
		copy(pcm[offset:], chunks[i].pcm)
		offset += count * whisperWindowBytes
	}
	return pcm, counts
}

// splitChunks cuts PCM16 mono at 16 kHz into requests of at most
// t.ChunkSeconds, each cut at the quietest t.CutWindow within t.CutSearch
// of the chunk's nominal end (MLXAudio's splitter, which Voxt's Qwen3-ASR
// used: past the end too, unless that could pass the server's limit), at
// least a second after the chunk's start; chunks shorter than
// t.MinChunkSeconds are padded with silence.
func (t *ASRTuning) splitChunks(pcm []byte) []chunk {
	total := len(pcm) / 2
	minSamples := int(t.MinChunkSeconds * sampleRate)
	padded := func(from, to int) []byte {
		b := pcm[from*2 : to*2]
		if to-from < minSamples {
			b = append(append([]byte(nil), b...), make([]byte, (minSamples-(to-from))*2)...)
		}
		return b
	}
	at := func(s int) time.Duration { return time.Duration(s) * time.Second / sampleRate }
	maxSamples := int(t.ChunkSeconds * sampleRate)
	if total <= maxSamples {
		return []chunk{{pcm: padded(0, total)}}
	}
	search := int(t.CutSearch.Seconds() * sampleRate)
	window := max(int(t.CutWindow.Seconds()*sampleRate), 1)
	pastEnd := t.ChunkSeconds+t.CutSearch.Seconds() <= 1200
	var out []chunk
	for start := 0; start < total; {
		end := min(start+maxSamples, total)
		// The rest fits in one chunk and its search: no cut, which could
		// only fall in the closing pause and leave a sliver of silence that
		// the model fills with words ("Okay.").
		if end >= total || pastEnd && total-start <= maxSamples+search {
			out = append(out, chunk{pcm: padded(start, total), offset: at(start)})
			break
		}
		from := max(start, end-search)
		to := end
		if pastEnd {
			to = min(total-search, end+search) // the last chunk keeps at least the search
		}
		cut := end
		if to-from > window {
			cut = vad.Quietest(pcm, from, to, window)
		}
		cut = max(cut, start+sampleRate)
		out = append(out, chunk{pcm: padded(start, min(cut, total)), offset: at(start)})
		start = cut
	}
	return out
}

// unspaced are the scripts written without spaces between words (the
// server's list): a join puts a space only between two other characters.
var unspaced = [][2]rune{
	{0x0E00, 0x0EFF}, {0x1000, 0x109F}, {0x1780, 0x17FF}, {0x2E80, 0x303F},
	{0x3040, 0x30FF}, {0x3400, 0x9FFF}, {0xF900, 0xFAFF}, {0xFF00, 0xFFEF},
	{0x20000, 0x2FA1F},
}

func spaced(r rune) bool {
	if r == utf8.RuneError || strings.ContainsRune(" \t\n\r\v\f 　", r) {
		return false
	}
	for _, u := range unspaced {
		if r >= u[0] && r <= u[1] {
			return false
		}
	}
	return true
}

// joinParts joins transcript pieces as the server joins segments: each
// trimmed, a space only between two characters of spaced scripts.
func joinParts(parts []string) string {
	var b strings.Builder
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		if b.Len() > 0 {
			last, _ := utf8.DecodeLastRuneInString(b.String())
			first, _ := utf8.DecodeRuneInString(p)
			if spaced(last) && spaced(first) {
				b.WriteByte(' ')
			}
		}
		b.WriteString(p)
	}
	return b.String()
}

// mossTag is a timestamp ([12.34]) or speaker label ([S01]): MOSS writes
// them even when its instruction asks for plain text. A bare integer
// ([1]) stays: a reference, not a timestamp.
var mossTag = regexp.MustCompile(`\[(?:\d+[.,]\d+|S\d+)\]`)

// mossTail is a tag's end at the text's start (0.00], S01]): MOSS also
// writes it bare, and a piece's text can begin with it. Mid-text it
// stays: a real 3.5] is the user's.
var mossTail = regexp.MustCompile(`^\s*(?:\d+[.,]\d+|S\d+)\]`)

// plainText is MOSS's text without those tags when it was asked for
// plain text; other models', and MOSS's other tasks', as it is.
func (a *ASR) plainText(text string) string {
	if !a.wantsPlainText() {
		return text
	}
	return stripTags(text)
}

// wantsPlainText: a is MOSS asked for plain text, not for its other tasks.
func (a *ASR) wantsPlainText() bool {
	return a.spec.Kind == kindMoss && a.spec.ASR.Instruction == mossPlain
}

// contextFor is the context of a Final request with the audio pcm. Past the
// 30 s MOSS encodes at once it often translates when asked for plain text (7
// of 89 English recordings came out in Spanish, Russian, Korean or
// Vietnamese; asked not to translate, just as many) and never did with the
// prompt it was trained on, whose tags plainText removes as well.
func (a *ASR) contextFor(context string, pcm []byte) string {
	if !a.wantsPlainText() || len(pcm) <= mossWindowBytes {
		return context
	}
	return mossDiarizePrompt + strings.TrimPrefix(context, mossPlain)
}

// mossCut is a tag the token budget or the loop stop ended before its bracket
// closed.
var mossCut = regexp.MustCompile(`\[[S\d.,]*$`)

// mossDigitLoop reports whether text is an unbracketed MOSS digit/timestamp
// loop stopped by the server's token-loop guard (24 tokens, at most 3
// distinct tokens, e.g. "2.0.0.1.1.1.1.1.1.1.1.1.1"). Normal numbers,
// versions, IPv4 addresses and lists of distinct values are left alone.
func mossDigitLoop(text string) bool {
	const (
		window      = 24
		maxDistinct = 3
		minSeps     = 6
	)
	s := strings.TrimSpace(text)
	if len(s) < window {
		return false
	}
	seps := 0
	for i := range len(s) {
		switch c := s[i]; {
		case c >= '0' && c <= '9', c == ' ', c == '\t':
		case c == '.' || c == ',':
			seps++
		default:
			return false
		}
	}
	if seps < minSeps {
		return false
	}
	var seen [128]bool
	distinct := 0
	for i := len(s) - window; i < len(s); i++ {
		if !seen[s[i]] {
			seen[s[i]] = true
			distinct++
		}
	}
	return distinct <= maxDistinct
}

// stripTags is text without MOSS's tags.
func stripTags(text string) string {
	var parts []string
	// The server puts a line break between the chunks of a long recording,
	// and each chunk's text can begin with a bare tail of its own and end in
	// a tag cut off.
	for chunk := range strings.SplitSeq(text, "\n") {
		chunk = mossCut.ReplaceAllString(mossTail.ReplaceAllString(chunk, ""), "")
		parts = append(parts, mossTag.Split(chunk, -1)...)
	}
	out := joinParts(parts)
	if mossDigitLoop(out) {
		return ""
	}
	return out
}

func itoa(v int) string { return strconv.Itoa(v) }

func ftoa(v float64) string { return strconv.FormatFloat(v, 'g', -1, 64) }

package compose

import (
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/lang"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
)

// Speech is cleaned up in pieces (docs/eval.md): where whole sentences
// change language, a small model loses the clean-up's rules (it returns
// the text as it is, or translates it into the language it starts in);
// and a long answer takes a slowed-down model half a minute, while a
// piece's answer reaches the overlay sooner and, when it fails, only its
// piece stays as recognised.
const (
	// LongWords: speech longer than this, in words, is composed in
	// pieces (as long as each other: 301 words are two of about 150).
	LongWords = 300
	// PieceWords is a piece's most words, unless one sentence is
	// longer and has no clause or space to cut at.
	PieceWords = 300
	// PieceChars is the most characters of a block of the live clean-up
	// (the session's livepolish.go): one piece by any count.
	PieceChars = 300
)

// words is text's length as the pieces count it: each character of a
// script written without spaces (Chinese, Japanese, Korean, Thai…) and
// of full-width punctuation is a word, and so is a run of letters and
// digits of any other script ("don't" is one).
func words(text string) int {
	n, inWord := 0, false
	for _, r := range text {
		switch {
		case unspaced(r):
			n, inWord = n+1, false
		case unicode.IsLetter(r) || unicode.IsDigit(r) || unicode.IsMark(r):
			if !inWord {
				n++
			}
			inWord = true
		case inWord && (r == '\'' || r == '’'):
		default:
			inWord = false
		}
	}
	return n
}

// unspaced reports a rune of a script written without spaces, or
// full-width punctuation.
func unspaced(r rune) bool {
	return fullWidth(r) || unicode.In(r, unicode.Hangul, unicode.Thai, unicode.Lao, unicode.Khmer, unicode.Myanmar)
}

// fullWidth reports a Chinese or Japanese character or punctuation mark: no
// space goes next to it, not even between sentences.
func fullWidth(r rune) bool {
	return unicode.In(r, unicode.Han, unicode.Hiragana, unicode.Katakana) ||
		(r >= 0x3000 && r <= 0x303F) || (r >= 0xFF00 && r <= 0xFFEF)
}

// Piece is a part of a long input: its text and what followed it in the
// input ("", a space, a line or a paragraph break).
type Piece struct {
	Text, After string
}

// Part is one request of an input composed in parts (BuildParts).
type Part struct {
	Output
	Piece
}

// BuildParts composes in as one request or, for Transcribe, one per
// piece of the speech (LanguagePieces: where the language changes, and
// over LongWords words). Translate and Rewrite are one request: a
// translation has one target language, and in pieces it was no better
// and slower (docs/eval.md).
// Every part has the whole input's system prompt and its piece as the user
// message (after the glossary picked from the whole text, when it is there):
// the parts share their prefix, which the model's prompt cache keeps.
//
// note (luojiaxuan): with Input.Before, each part's user message opens with
// the cleaned text before the input (before.go).
func BuildParts(in Input) ([]Part, error) { return buildParts(in, false) }

// GrowingParts is BuildParts for a recording's transcript so far, asked
// again as it grows (the iOS core's early clean-up): pieces end at a fixed
// length, not one from the total, so a longer transcript keeps the pieces
// a shorter one settled, and their early answers stay usable.
func GrowingParts(in Input) ([]Part, error) { return buildParts(in, true) }

func buildParts(in Input, growing bool) ([]Part, error) {
	out, err := Build(in)
	if err != nil {
		return nil, err
	}
	if in.Task != Transcribe {
		return []Part{{Output: out, Piece: Piece{Text: in.Text}}}, nil
	}
	most := in.PieceWords
	if most <= 0 {
		most = PieceWords
	}
	pieces := languagePieces(in.Text, most, growing)
	parts := make([]Part, len(pieces))
	for i, p := range pieces {
		o, piece := out, in
		piece.Text = p.Text
		o.User = out.withGlossary(userMessage(piece))
		parts[i] = Part{Output: o, Piece: p}
	}
	return parts, nil
}

// JoinParts joins the answers of parts, in order (fewer answers than
// parts: those so far). Empty answers are skipped. Between two answers
// goes Space, or a line break when one of them has lines of its own.
func JoinParts(parts []Part, answers []string) string {
	var b strings.Builder
	prev, after := "", ""
	for i, a := range answers {
		a = strings.TrimSpace(a)
		if a == "" {
			continue
		}
		if prev != "" {
			space := Space(prev, a, after)
			if !strings.Contains(space, "\n") && (strings.Contains(prev, "\n") || strings.Contains(a, "\n")) {
				space = "\n"
			}
			b.WriteString(space)
		}
		b.WriteString(a)
		prev = a
		if i < len(parts) {
			after = parts[i].After
		}
	}
	return b.String()
}

// Space is what goes between two cleaned texts that have the white space sep
// between them in the input: its line or paragraph break, else a space after
// Latin script, nothing next to Chinese or Japanese, and between others a
// space where the input has one. A closing quote, an ellipsis or a dash is in
// the script of the text before it, and so are ー and ・.
func Space(prev, next, sep string) string {
	last, _ := utf8.DecodeLastRuneInString(prev)
	said, _ := utf8.DecodeLastRuneInString(strings.TrimRight(prev, "”’…—ー・"))
	first, _ := utf8.DecodeRuneInString(next)
	switch {
	case strings.Contains(sep, "\n\n"):
		return "\n\n"
	case strings.Contains(sep, "\n"):
		return "\n"
	case last < utf8.RuneSelf || sep != "" && !fullWidth(said) && !fullWidth(first):
		return " "
	}
	return ""
}

// A sentence ends after its stops, wherever they stand, or after a full stop
// before white space, and after the quotes and brackets that close there. More
// marks stay with it up to the next white space ("Are you coming?", he asked);
// » too, which opens a quote in Danish and German when a letter follows it.
const (
	stops   = `。！？!?；;…` + lang.QuestionMarks + lang.Semicolons
	closers = `”’"'」』）)\]`
	marks   = stops + closers + `».,:` + lang.FullStops + lang.Commas
)

// boundaries split a text, strongest first: after a sentence (its
// closing quotes too) or a line, after a clause, at a space.
var boundaries = []*regexp.Regexp{
	regexp.MustCompile(`(?:[` + stops + `]+[` + closers + `]*(?:[` + marks + `]+(?:\s|$))?|[.` + lang.FullStops + `][»` + closers + `]*(?:\s|$))\s*|\n\s*`),
	regexp.MustCompile(`[，,、：:]\s*|[` + lang.Commas + `]\s+`),
	regexp.MustCompile(`\s+`),
}

// Pieces cuts text into pieces of at most PieceWords words when it
// is longer than LongWords (else one piece): at sentence ends, a piece
// ending at a paragraph once it is half as long as planned, a sentence
// longer than a piece at its clauses, then its spaces, then anywhere.
// The pieces are about as long as each other. Joined with their After,
// they are text, trimmed.
func Pieces(text string) []Piece { return PiecesOf(text, PieceWords) }

// PiecesOf is Pieces with pieces of at most most words, cut when the text
// is longer than one (settings.CleanTuning.PartWords; LongWords and
// PieceWords are both 300).
func PiecesOf(text string, most int) []Piece { return piecesOf(text, most, false) }

func piecesOf(text string, most int, growing bool) []Piece {
	text = strings.TrimSpace(text)
	if words(text) <= most {
		return []Piece{{Text: text}}
	}
	return pack(text, 0, most, growing)
}

// Head is the start of text of at most most words, cut where Pieces cuts:
// after the last sentence that fits, else inside the first sentence at a
// clause, then a space, then anywhere.
func Head(text string, most int) string {
	text = strings.TrimSpace(text)
	if words(text) <= most {
		return text
	}
	return head(text, 0, most)
}

func head(text string, level, most int) string {
	var b strings.Builder
	n := 0
	for _, u := range units(text, level) {
		w := words(u.Text)
		if n+w <= most {
			b.WriteString(u.Text + u.After)
			n += w
			continue
		}
		if n == 0 { // the first unit alone is too long: cut it finer
			if level+1 < len(boundaries) {
				return head(u.Text, level+1, most)
			}
			r := []rune(u.Text)
			return string(r[:min(most, len(r))])
		}
		break
	}
	return strings.TrimSpace(b.String())
}

// LanguagePieces is Pieces, also cut wherever whole sentences change
// language, at any length: runs of sentences whose words are mostly
// Chinese, Japanese or Korean apart from runs of other sentences (a
// Chinese sentence with English words is Chinese; one without letters
// goes with the run before it), each run cut as Pieces cuts it.
func LanguagePieces(text string) []Piece { return LanguagePiecesOf(text, PieceWords) }

// LanguagePiecesOf is LanguagePieces with pieces of at most most words.
func LanguagePiecesOf(text string, most int) []Piece { return languagePieces(text, most, false) }

func languagePieces(text string, most int, growing bool) []Piece {
	text = strings.TrimSpace(text)
	var runs []Piece
	runCJK, runLetters := false, false
	for _, u := range units(text, 0) {
		cjk, letters := cjkWords(u.Text)
		if len(runs) > 0 && (!letters || !runLetters || cjk == runCJK) {
			last := &runs[len(runs)-1]
			last.Text += last.After + u.Text
			last.After = u.After
			if letters && !runLetters {
				runCJK, runLetters = cjk, true
			}
			continue
		}
		runs = append(runs, u)
		runCJK, runLetters = cjk, letters
	}
	if len(runs) <= 1 {
		return piecesOf(text, most, growing)
	}
	var out []Piece
	for _, r := range runs {
		ps := piecesOf(r.Text, most, growing)
		ps[len(ps)-1].After = r.After
		out = append(out, ps...)
	}
	return out
}

// cjkWords: whether text is mostly Chinese, Japanese or Korean, counting
// words (an ideograph, kana or Hangul syllable, or a word of letters), and
// whether it has words at all.
func cjkWords(text string) (cjk, words bool) {
	part, n := share(text, isCJK)
	return n > 0 && part >= 0.5, n > 0
}

func isCJK(r rune) bool {
	return unicode.In(r, unicode.Han, unicode.Hiragana, unicode.Katakana, unicode.Hangul)
}

// Words is text's length in words as the pieces count it (see words).
func Words(text string) int { return words(text) }

// Batches groups units of these sizes, in order, the way a long text's
// pieces are grouped: into about ceil(total/most) groups of about the same
// size, none above most unless one unit alone is. It returns how many
// units each group has. A meeting's correction groups its lines with it.
func Batches(sizes []int, most int) []int { return batches(sizes, nil, nil, most, false) }

// batches is Batches; a unit marked in para ends a paragraph, where a
// group may end once it is half as long as planned. growing (GrowingParts):
// groups are planned at half of most whatever the total, so a group ends
// where it would in any longer list that starts the same. A unit marked in
// hold does not end a group: the unit after it belongs with it.
func batches(sizes []int, para, hold []bool, most int, growing bool) []int {
	total := 0
	for _, s := range sizes {
		total += s
	}
	most = max(most, 1)
	target := total / max((total+most-1)/most, 1)
	if growing {
		target = most / 2
	}
	var out []int
	count, size := 0, 0
	flush := func() {
		if count > 0 {
			out = append(out, count)
		}
		count, size = 0, 0
	}
	for i, un := range sizes {
		if un > most {
			flush()
			out = append(out, 1)
			continue
		}
		if size+un > most {
			flush()
		}
		count++
		size += un
		if (size >= target || para != nil && para[i] && size >= target/2) && (hold == nil || !hold[i]) {
			flush()
		}
	}
	flush()
	return out
}

// correction opens a sentence that corrects one before it ("不对，…", "前面说的…改成…").
var correction = regexp.MustCompile(`(?i)^(?:[哦噢嗯呃啊]|oh|uh|um)?[，,\s]*(?:不对|不是[，,]|不[，,]|错了|说错|我是说|等等|应该是|改成|换成|改到|(?:前面|刚才|刚刚|上面|之前)说的|no wait|wait\b|sorry\b|i mean\b|actually\b|scratch that)`)

// holds marks the sentences a growing part may not end with: one of the
// two before a correction ("…三点。地点在三楼。不对，改成四点。"), so the
// correction and what it corrects are cleaned in one part, and one of the
// two before the sentence still being spoken or not said yet, which may
// turn out to be one (a part settled while recording never changes later).
func holds(us []Piece) []bool {
	hold := make([]bool, len(us))
	if len(us) == 0 {
		return hold
	}
	last := us[len(us)-1].Text
	ms := boundaries[0].FindAllStringIndex(last, -1)
	open := len(ms) == 0 || ms[len(ms)-1][1] < len(last)
	for i := 0; i+1 < len(us); i++ {
		for k := i + 1; k <= i+2; k++ {
			hold[i] = hold[i] || k == len(us) || k+1 == len(us) && open || correction.MatchString(us[k].Text)
		}
	}
	for j := range us { // a back-reference holds every sentence from the one it names, which is then cleaned again
		m := backRef.FindStringSubmatch(us[j].Text)
		if m == nil {
			continue
		}
		if t := referred(us[:j], m[1]); t >= 0 {
			for i := t; i < j; i++ {
				hold[i] = true
			}
		}
	}
	return hold
}

// backRef is a correction that names what it corrects ("前面说的评审会时间，改成…"): the name, up to the
// first clause mark or verb, is group 1. Without that end the name may still be growing.
var backRef = regexp.MustCompile(`^(?:[哦噢嗯呃啊])?[，,\s]*(?:前面|刚才|刚刚|上面|之前)(?:说|提|讲)到?的\s*(.+?)\s*(?:[，,、：:]|改成|换成|改到|改为|应该|要改)`)

// referred is the latest sentence of us that shares the longest run of letters and digits with name (at least 2),
// or -1: the speaker's name for a value ("评审会时间") rarely repeats the sentence that holds it ("评审会定在三点").
func referred(us []Piece, name string) int {
	key := []rune(strings.ToLower(name))
	best, at := 2, -1
	for t, u := range us {
		if n := commonRun(key, []rune(strings.ToLower(u.Text))); n >= best {
			best, at = n, t
		}
	}
	return at
}

// commonRun is the length of the longest run of letters or digits found in both a and b.
func commonRun(a, b []rune) int {
	best := 0
	prev := make([]int, len(b)+1)
	for _, x := range a {
		cur := make([]int, len(b)+1)
		for k, y := range b {
			if x == y && (unicode.IsLetter(x) || unicode.IsDigit(x)) {
				cur[k+1] = prev[k] + 1
				best = max(best, cur[k+1])
			}
		}
		prev = cur
	}
	return best
}

// pack cuts text at the boundaries of level and below, grouping its units
// with batches; a unit longer than most is cut at the next level.
func pack(text string, level, most int, growing bool) []Piece {
	us := units(text, level)
	sizes, para := make([]int, len(us)), make([]bool, len(us))
	for i, u := range us {
		sizes[i], para[i] = words(u.Text), strings.Contains(u.After, "\n\n")
	}
	var hold []bool
	if growing && level == 0 {
		hold = holds(us)
	}
	var out []Piece
	i := 0
	for _, k := range batches(sizes, para, hold, most, growing) {
		group := us[i : i+k]
		i += k
		if k == 1 && sizes[i-1] > most {
			var sub []Piece
			if level+1 < len(boundaries) {
				sub = pack(group[0].Text, level+1, most, growing)
			} else {
				sub = hardCut(group[0].Text, most)
			}
			sub[len(sub)-1].After = group[0].After
			out = append(out, sub...)
			continue
		}
		var b strings.Builder
		for j, u := range group {
			if j > 0 {
				b.WriteString(group[j-1].After)
			}
			b.WriteString(u.Text)
		}
		out = append(out, Piece{Text: b.String(), After: group[k-1].After})
	}
	if len(out) > 0 {
		out[len(out)-1].After = ""
	}
	return out
}

// units are text cut after each boundary of level, the white space after
// a cut in After.
func units(text string, level int) []Piece {
	var out []Piece
	start := 0
	for _, m := range boundaries[level].FindAllStringIndex(text, -1) {
		if inMark(text, m[0]) {
			continue
		}
		end := m[1]
		body := strings.TrimRight(text[start:end], " \t\r\n")
		if body == "" {
			if len(out) > 0 {
				out[len(out)-1].After += text[start:end]
			}
		} else {
			out = append(out, Piece{Text: body, After: text[start+len(body) : end]})
		}
		start = end
	}
	if start < len(text) {
		out = append(out, Piece{Text: text[start:]})
	}
	return out
}

// hardCut cuts text into pieces of equal length, the last resort, never
// inside a snippet's mark.
func hardCut(text string, most int) []Piece {
	var at []int // the byte each rune starts at, and the end
	for i := range text {
		at = append(at, i)
	}
	runes := len(at)
	at = append(at, len(text))
	n := (runes + most - 1) / most
	size := (runes + n - 1) / n
	var out []Piece
	for i := 0; i < runes; {
		j := min(i+size, runes)
		for j < runes && inMark(text, at[j]) {
			j++
		}
		out = append(out, Piece{Text: text[at[i]:at[j]]})
		i = j
	}
	return out
}

// inMark says whether byte i of text is inside the mark around a
// snippet's trigger (snippet.Mark), which a piece must not cut: the
// model would lose the trigger.
func inMark(text string, i int) bool {
	return strings.LastIndex(text[:i], snippet.Open) > strings.LastIndex(text[:i], snippet.Close)
}

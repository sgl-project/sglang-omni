package eval

import (
	"strings"
	"unicode"
)

// Punct is how an answer's punctuation compares with the expected one's, in
// the gaps between two of their tokens. The mark that ends the text is not
// counted. The words are Compare's to score.
type Punct struct {
	Wanted, Found int // gaps with a mark: in the expected answer, in the answer
	Right         int // gaps with a mark in both
	SameMark      int // of those, with the same kind of mark
}

// Add sums two comparisons.
func (p Punct) Add(o Punct) Punct {
	return Punct{p.Wanted + o.Wanted, p.Found + o.Found, p.Right + o.Right, p.SameMark + o.SameMark}
}

// Precision is the share of the answer's marks that belong where they are
// (1 when it has none).
func (p Punct) Precision() float64 { return share(p.Right, p.Found) }

// Recall is the share of the expected marks that the answer has (1 when
// none is expected).
func (p Punct) Recall() float64 { return share(p.Right, p.Wanted) }

// Kind is the share of the marks in the right place that are also of the
// right kind: comma, end of a sentence or question.
func (p Punct) Kind() float64 { return share(p.SameMark, p.Right) }

func share(n, of int) float64 {
	if of == 0 {
		return 1
	}
	return float64(n) / float64(of)
}

// The kinds of mark, the stronger the higher: of two in one gap it counts.
const (
	noMark = iota
	commaMark
	endMark
	questionMark
)

type marked struct {
	token string
	mark  int // the mark after it
}

func markedTokens(text string) []marked {
	var out []marked
	var word []rune
	flush := func() {
		if len(word) > 0 {
			out = append(out, marked{token: string(word)})
			word = word[:0]
		}
	}
	rs := []rune(Normalize(text))
	for i, r := range rs {
		switch {
		case isCJK(r):
			flush()
			out = append(out, marked{token: string(r)})
		case unicode.IsLetter(r) || unicode.IsDigit(r) || r == '\'' && len(word) > 0:
			word = append(word, r)
		case r == '.' && len(word) > 0 && i+1 < len(rs) && unicode.IsDigit(word[len(word)-1]) && unicode.IsDigit(rs[i+1]):
			word = append(word, r) // "2.1"
		default:
			flush()
			mark := noMark
			switch {
			case r == '?':
				mark = questionMark
			case strings.ContainsRune(".。!…", r):
				mark = endMark
			case strings.ContainsRune(",、;:", r):
				mark = commaMark
			}
			if len(out) > 0 {
				out[len(out)-1].mark = max(out[len(out)-1].mark, mark)
			}
		}
	}
	flush()
	return out
}

// ComparePunct aligns got's tokens with want's and compares the marks
// between them. Where one has a token the other lacks, its mark counts for
// the gap before it.
func ComparePunct(want, got string) Punct {
	w, g := markedTokens(want), markedTokens(got)
	d := make([][]int, len(w)+1)
	for i := range d {
		d[i] = make([]int, len(g)+1)
		d[i][0] = i
	}
	for j := range d[0] {
		d[0][j] = j
	}
	differ := func(i, j int) int {
		if w[i-1].token == g[j-1].token {
			return 0
		}
		return 1
	}
	for i := 1; i <= len(w); i++ {
		for j := 1; j <= len(g); j++ {
			d[i][j] = min(d[i-1][j-1]+differ(i, j), d[i-1][j]+1, d[i][j-1]+1)
		}
	}
	// From the end: the marks of the gaps, the text's own end first.
	var gaps [][2]int
	var wLost, gLost int // marks of tokens only one side has
	for i, j := len(w), len(g); i > 0 || j > 0; {
		switch {
		case i > 0 && j > 0 && d[i][j] == d[i-1][j-1]+differ(i, j):
			gaps = append(gaps, [2]int{max(w[i-1].mark, wLost), max(g[j-1].mark, gLost)})
			wLost, gLost = noMark, noMark
			i, j = i-1, j-1
		case i > 0 && d[i][j] == d[i-1][j]+1:
			wLost = max(wLost, w[i-1].mark)
			i--
		default:
			gLost = max(gLost, g[j-1].mark)
			j--
		}
	}
	var p Punct
	for n, gap := range gaps {
		if n == 0 {
			continue
		}
		if gap[0] != noMark {
			p.Wanted++
		}
		if gap[1] != noMark {
			p.Found++
		}
		if gap[0] != noMark && gap[1] != noMark {
			p.Right++
			if gap[0] == gap[1] {
				p.SameMark++
			}
		}
	}
	return p
}

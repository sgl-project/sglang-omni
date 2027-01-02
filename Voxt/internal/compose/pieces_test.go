package compose

import (
	"slices"
	"strings"
	"testing"
	"unicode/utf8"
)

// joinPieces is the pieces with what followed them: the input again.
func joinPieces(ps []Piece) string {
	var b strings.Builder
	for _, p := range ps {
		b.WriteString(p.Text + p.After)
	}
	return b.String()
}

func runes(s string) int { return utf8.RuneCountInString(s) }

// TestPieces: short text is one piece; long text is cut at sentence
// ends into pieces of at most PieceWords, about as long as each other,
// that give the text back; a paragraph ends a piece early; a sentence
// longer than a piece is cut at clauses, then spaces, then anywhere.
func TestPieces(t *testing.T) {
	zh := "嗯，那个，我们下周二，呃不对，下周三下午三点开个会，讨论一下预算。" // 33 characters
	en := "Let's ship the release on Friday, no wait, on Thursday morning. "
	for _, c := range []struct {
		name    string
		text    string
		n       int // pieces
		longest int // the longest piece's words at most
		ends    string
	}{
		{"short", strings.Repeat(zh, 9), 1, 297, "。"},
		{"just over", strings.Repeat(zh, 11), 2, 198, "。"},
		{"chinese", strings.Repeat(zh, 20), 3, PieceWords, "。"},
		{"english of 99 words", strings.Repeat(en, 9), 1, 99, "."},
		{"english of 407 words", strings.Repeat(en, 37), 2, PieceWords, "."},
		{"mixed", strings.Repeat(en+zh, 12), 2, PieceWords, "。."},
		{"hindi of 407 words", strings.Repeat("हम शुक्रवार को नया संस्करण जारी करेंगे, नहीं, गुरुवार की सुबह। ", 37), 2, PieceWords, "।"},
		{"no stops", strings.Repeat("我们下周三下午三点开个会，", 50), 3, PieceWords, "，"},
		{"arabic, no stops", strings.Repeat("سنطلق الإصدار يوم الجمعة أو صباح الخميس، ", 45), 2, PieceWords, "،"},
		{"arabic, commas only in numbers", strings.Repeat("السعر 10،000 ريال ", 120), 2, PieceWords, "ر0ل"},
		{"no punctuation", strings.Repeat("abcdefghi ", 400), 2, PieceWords, "i"},
		{"one long word", strings.Repeat("会", 700), 3, PieceWords, "会"},
	} {
		t.Run(c.name, func(t *testing.T) {
			ps := Pieces(c.text)
			if len(ps) != c.n {
				t.Fatalf("%d pieces, want %d: %q", len(ps), c.n, ps)
			}
			if got := joinPieces(ps); got != strings.TrimSpace(c.text) {
				t.Errorf("joined %q", got)
			}
			if ps[len(ps)-1].After != "" {
				t.Errorf("the last piece is followed by %q", ps[len(ps)-1].After)
			}
			shortest, longest := words(c.text), 0
			for _, p := range ps {
				n := words(p.Text)
				shortest, longest = min(shortest, n), max(longest, n)
				if p.Text != strings.TrimSpace(p.Text) {
					t.Errorf("piece %q not trimmed", p.Text)
				}
				last, _ := utf8.DecodeLastRuneInString(p.Text)
				if !strings.ContainsRune(c.ends, last) {
					t.Errorf("piece ends in %q: %q", last, p.Text)
				}
			}
			if longest > c.longest {
				t.Errorf("a piece of %d words", longest)
			}
			if c.n > 1 && shortest < longest/2 {
				t.Errorf("pieces of %d to %d words", shortest, longest)
			}
		})
	}
	para := strings.Repeat(zh, 5) + "\n\n" + strings.Repeat(zh, 8)
	ps := Pieces(para)
	if len(ps) != 3 || ps[0].After != "\n\n" || runes(ps[0].Text) != 5*runes(zh) || joinPieces(ps) != para {
		t.Errorf("paragraph: %q", ps)
	}
}

// TestWords: Chinese counts by character with its punctuation, spaced
// scripts by word, a number as one; Thai has no spaces, so by character.
func TestWords(t *testing.T) {
	for text, want := range map[string]int{
		"":                        0,
		"我们下周三开会。":                8,
		"Let's ship on Thursday.": 4,
		"don’t state-of-the-art":  5,
		"服务用 Kubernetes 部署 2 个":   8,
		"1,234 items":             3,
		"สวัสดี":                  6,
		"안녕하세요 여러분":               8,
		"…!!! ":                   0,
	} {
		if got := words(text); got != want {
			t.Errorf("%q: %d words, want %d", text, got, want)
		}
	}
}

// TestLanguagePieces: speech is cut where whole sentences change
// language, at any length; a sentence with words of the other script, or
// with no letters, stays with its run; one language is one piece, as
// Pieces cuts it.
func TestLanguagePieces(t *testing.T) {
	zh := "嗯，那个，我们下周二，呃不对，下周三下午三点开个会，讨论一下预算。"
	for _, c := range []struct {
		name, text string
		want       []string
	}{
		{"alternating", "So um, update the docs. 嗯，我们下周三开会。Let's ship on Thursday. OK.",
			[]string{"So um, update the docs.", "嗯，我们下周三开会。", "Let's ship on Thursday. OK."}},
		{"words of the other script", "我们的服务用 Kubernetes 部署，CPU 占用太高了，需要 scale out。今天下午我们 review 一下这个 PR。",
			[]string{"我们的服务用 Kubernetes 部署，CPU 占用太高了，需要 scale out。今天下午我们 review 一下这个 PR。"}},
		{"no letters", "123. 我们开会。Let's go! 456。", []string{"123. 我们开会。", "Let's go! 456。"}},
		{"one language", zh + zh, []string{zh + zh}},
	} {
		ps := LanguagePieces(c.text)
		var got []string
		for _, p := range ps {
			got = append(got, p.Text)
		}
		if strings.Join(got, "|") != strings.Join(c.want, "|") || joinPieces(ps) != c.text {
			t.Errorf("%s: %q", c.name, ps)
		}
	}
	// A long run is cut by length too.
	long := strings.Repeat(zh, 20) + "Let's ship on Thursday."
	if ps := LanguagePieces(long); len(ps) != 4 || ps[3].Text != "Let's ship on Thursday." || joinPieces(ps) != long {
		t.Errorf("long run: %d pieces %q", len(ps), ps)
	}
}

// TestBuildParts: Transcribe of long or mixed speech gets a part per
// piece, every one with the same system prompt and no example turn;
// Translate, Rewrite and short speech get one.
func TestBuildParts(t *testing.T) {
	zh := "嗯，那个，我们下周二，呃不对，下周三下午三点开个会，讨论一下预算。"
	long := strings.Repeat(zh, 14) + "Auralink 的发布计划。"
	glossary := []Term{{Term: "Auralink"}}
	for i := range 40 {
		glossary = append(glossary, Term{Term: "term" + strings.Repeat("x", i)})
	}
	in := Input{Task: Transcribe, Cleanup: true, MainLanguage: "zh", Glossary: glossary, Text: long}
	parts, err := BuildParts(in)
	if err != nil {
		t.Fatal(err)
	}
	whole, _ := Build(in)
	if len(parts) != 2 {
		t.Fatalf("%d parts", len(parts))
	}
	for i, p := range parts {
		// The glossary of a large dictionary is the whole text's, in each
		// user message: Auralink is in the last piece only.
		if p.System != whole.System || len(p.History) != 0 || p.User != whole.Glossary+"\n\n"+UserMessage(p.Text) ||
			!strings.Contains(p.User, "- Auralink") || strings.Contains(p.System, "Auralink") {
			t.Errorf("part %d: %+v", i, p)
		}
	}
	for _, in := range []Input{
		{Task: Translate, Cleanup: true, TargetLanguage: "en", Text: long},
		{Task: Translate, Cleanup: true, TargetLanguage: "en", Text: "So um, update the docs. 嗯，我们下周三开会。"},
		{Task: Translate, Selected: true, TargetLanguage: "en", Text: long},
		{Task: Rewrite, Instruction: "shorter", Text: long},
		{Task: Transcribe, Text: zh},
	} {
		parts, err := BuildParts(in)
		if err != nil || len(parts) != 1 || parts[0].Text != in.Text {
			t.Errorf("%s: %d parts, %v", in.Task, len(parts), err)
		}
	}
	if parts, _ := BuildParts(Input{Task: Transcribe, Text: "So um, update the docs. 嗯，我们下周三开会。"}); len(parts) != 2 {
		t.Errorf("mixed Transcribe: %d parts", len(parts))
	}
}

// TestJoinParts: answers joined with the input's breaks and spaces, a space
// after Latin script, nothing next to Chinese; empty answers skipped.
func TestJoinParts(t *testing.T) {
	parts := []Part{{Piece: Piece{After: " "}}, {Piece: Piece{After: ""}}, {Piece: Piece{After: "\n\n"}}, {}}
	for _, c := range []struct {
		answers []string
		want    string
	}{
		{[]string{"我们开会。", "Let's go.", "好的。", "Bye."}, "我们开会。Let's go. 好的。\n\nBye."},
		{[]string{"One.", "", "Two."}, "One. Two."},
		{[]string{"“Let's go.”", "Then home."}, "“Let's go.” Then home."},
		{[]string{"他说：“走吧。”", "然后回家。"}, "他说：“走吧。”然后回家。"},
		{[]string{"他说：“没问题。”", "OK，那就这样。"}, "他说：“没问题。”OK，那就这样。"},
		{[]string{"我想想……", "OK，那就这样。"}, "我想想……OK，那就这样。"},
		{[]string{"またね", "さようなら"}, "またねさようなら"},
		{[]string{"हम घर गए।", "然后回家。"}, "हम घर गए।然后回家。"},
		{[]string{"新しいサーバー", "API も新しい"}, "新しいサーバーAPI も新しい"},
		{[]string{"- a\n- b", "Then."}, "- a\n- b\nThen."},
		{[]string{"", "", "- a\n- b", "Then."}, "- a\n- b\n\nThen."},
		{[]string{" 开会。 "}, "开会。"},
		{nil, ""},
	} {
		if got := JoinParts(parts, c.answers); got != c.want {
			t.Errorf("%q: %q, want %q", c.answers, got, c.want)
		}
	}
}

// TestJoinPartsWhiteSpace: any white space between two parts of the input is
// a space between their answers.
func TestJoinPartsWhiteSpace(t *testing.T) {
	for _, after := range []string{" ", "\t", "\u00a0", "\u2009"} {
		parts := []Part{{Piece: Piece{After: after}}, {}}
		if got, want := JoinParts(parts, []string{"हम घर गए।", "फिर मिले।"}), "हम घर गए। फिर मिले।"; got != want {
			t.Errorf("after %q: %q, want %q", after, got, want)
		}
	}
}

// TestLongSpeechKeepsItsSpaces: a long text cleaned in parts has the space
// between two parts that the input has there, in every script that writes one.
func TestLongSpeechKeepsItsSpaces(t *testing.T) {
	for name, sentence := range map[string]string{
		"Arabic":                       "هل التقينا يوم الثلاثاء وتحدثنا عن خطة العام المقبل؟ ",
		"English, with quotes":         "“We met on Tuesday.” ",
		"Hindi":                        "हम मंगलवार को मिले और अगले साल की योजना पर बात की। ",
		"Korean, without punctuation":  "화요일에 만나서 내년 계획에 대해 이야기했어요 ",
		"Russian, without punctuation": "мы встретились во вторник и обсудили план на следующий год ",
		"Thai":                         "เราพบกันวันอังคาร และคุยเรื่องแผนปีหน้า ",
		"Thai, without spaces":         "เราพบกันวันอังคารและคุยเรื่องแผนปีหน้า",
		"Chinese":                      "我们周二见了面，聊了聊明年的计划。",
		"Japanese":                     "火曜日に会って、来年の計画について話しました。",
	} {
		text := strings.TrimSpace(strings.Repeat(sentence, 80))
		parts, err := BuildParts(Input{Task: Transcribe, Text: text})
		if err != nil || len(parts) < 2 {
			t.Fatalf("%s: %d parts, %v", name, len(parts), err)
		}
		var answers []string
		for _, p := range parts {
			answers = append(answers, p.Text)
		}
		if got := JoinParts(parts, answers); got != text {
			t.Errorf("%s: %d spaces of %d are left", name, strings.Count(got, " "), strings.Count(text, " "))
		}
	}
}

// TestPiecesKeepMarks: a piece never ends inside a snippet's mark, at a
// space, a full stop or anywhere.
func TestPiecesKeepMarks(t *testing.T) {
	for _, text := range []string{
		strings.Repeat("word ", 296) + "⟦my email address⟧ " + strings.Repeat("more ", 296),
		strings.Repeat("Words here. ", 147) + "⟦Dr. Smith's office⟧ " + strings.Repeat("More there. ", 147),
		strings.Repeat("字", 290) + "⟦我的邮箱⟧" + strings.Repeat("字", 200),
		strings.Repeat("字", 296) + "⟦我的邮箱⟧" + strings.Repeat("字", 296),
	} {
		pieces := LanguagePieces(text)
		if len(pieces) < 2 {
			t.Fatalf("one piece for %d characters", len([]rune(text)))
		}
		for _, p := range pieces {
			if strings.Count(p.Text, "⟦") != strings.Count(p.Text, "⟧") {
				t.Errorf("a piece cuts a mark: %q", p.Text)
			}
		}
	}
}

// TestBatchesArePieces: Batches groups units as PiecesOf groups a text's
// sentences, so a meeting's lines go to the model in parts of the same
// size as a dictation's.
func TestBatchesArePieces(t *testing.T) {
	var lines []string
	var sizes []int
	for i := range 40 {
		l := strings.TrimSpace(strings.Repeat("word ", 5+i*7%23)) + "."
		lines, sizes = append(lines, l), append(sizes, Words(l))
	}
	for _, most := range []int{30, 100, PieceWords, 5000} {
		var got []int
		for _, p := range PiecesOf(strings.Join(lines, "\n"), most) {
			got = append(got, len(strings.Split(p.Text, "\n")))
		}
		if want := Batches(sizes, most); !slices.Equal(got, want) {
			t.Errorf("most %d: pieces of %v lines, Batches %v", most, got, want)
		}
	}
	if got := Batches([]int{5, 50, 5}, 10); !slices.Equal(got, []int{1, 1, 1}) {
		t.Errorf("a unit longer than most: %v, want a group of its own", got)
	}
}

// TestHeadFillsItsWords: Head keeps as many whole sentences as fit, not
// the first of equal pieces, in English and in Chinese.
func TestHeadFillsItsWords(t *testing.T) {
	for _, c := range []struct{ text, want string }{
		{strings.Repeat("One two three four five. ", 5), strings.TrimSpace(strings.Repeat("One two three four five. ", 4))},
		{strings.Repeat("一二三四五。", 5), strings.Repeat("一二三四五。", 3)}, // 。 is a word too
		{"一二三四五六七八九十一二三四五六七八九十一二三", "一二三四五六七八九十一二三四五六七八九十一二"},
	} {
		if got := Head(c.text, 22); got != c.want {
			t.Errorf("Head(%q, 22) = %q, want %q", c.text, got, c.want)
		}
	}
}

package lang

import (
	_ "embed"
	"slices"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"
)

//go:embed STCharacters.txt
var simplifiedTraditionalCharacters string

//go:embed STPhrases.txt
var simplifiedTraditionalPhrases string

//go:embed TSCharacters.txt
var traditionalSimplifiedCharacters string

//go:embed TSPhrases.txt
var traditionalSimplifiedPhrases string

// usualVariants are characters Taiwan and Hong Kong write as Simplified does,
// though the tables give another Traditional form (群, 羣).
const usualVariants = "唇峰床秘群抬晒灶痴粽肴雇"

// taiwanForms turns the conversion tables' Traditional characters into the
// ones Taiwan writes (裡, not 裏), as OpenCC's TWVariants does.
var taiwanForms = strings.NewReplacer("裏", "裡", "爲", "為", "着", "著", "臺", "台", "羣", "群", "衆", "眾",
	"纔", "才", "麪", "麵", "脣", "唇", "牀", "床", "祕", "秘", "峯", "峰", "啓", "啟", "僞", "偽", "喫", "吃",
	"竈", "灶", "糉", "粽", "癡", "痴", "擡", "抬", "踊", "踴", "鉢", "缽", "檐", "簷", "棱", "稜")

type chineseConversion struct {
	characters map[rune]rune
	// only are the characters that text already in the target script does not
	// have: 发 is Simplified only, while 后 is also Traditional (皇后).
	only           map[rune]bool
	phrases        map[string]string
	maxPhraseRunes int
}

var simplifiedToTraditional = sync.OnceValue(func() *chineseConversion {
	return newChineseConversion(simplifiedTraditionalCharacters, simplifiedTraditionalPhrases)
})

var traditionalToSimplified = sync.OnceValue(func() *chineseConversion {
	return newChineseConversion(traditionalSimplifiedCharacters, traditionalSimplifiedPhrases)
})

// RenderChineseScript renders Chinese text in the script the language tag
// names. A tag without a Hans or Hant script leaves the text unchanged.
//
// Text already in Traditional stays as it is, so rendering twice is safe:
// characters both scripts have would be converted again (干擾 to 幹擾).
func RenderChineseScript(text, languageTag string) string {
	languageTag = strings.ToLower(strings.ReplaceAll(languageTag, "_", "-"))
	switch {
	case strings.Contains(languageTag, "hans"):
		return renderChineseConversion(text, "Traditional-Simplified", traditionalToSimplified())
	case strings.Contains(languageTag, "hant"):
		return renderTraditional(text)
	default:
		return text
	}
}

// renderTraditional converts text clause by clause, but for the clauses
// written in Traditional already, in the characters Taiwan writes.
func renderTraditional(text string) string {
	convert := func(s string) string {
		return taiwanForms.Replace(renderChineseConversion(s, "Simplified-Traditional", simplifiedToTraditional()))
	}
	if !strings.ContainsFunc(text, func(r rune) bool { return traditionalToSimplified().only[r] }) {
		return convert(text)
	}
	var out strings.Builder
	for len(text) > 0 {
		end := strings.IndexFunc(text, func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsNumber(r) && !unicode.IsMark(r) })
		switch end {
		case 0:
			_, end = utf8.DecodeRuneInString(text)
		case -1:
			end = len(text)
		}
		clause := text[:end]
		if InChineseScript(clause, "zh-Hans") {
			clause = convert(clause)
		} else if !InChineseScript(clause, "zh-Hant") {
			clause = convertAround(clause, traditionalWords(), convert)
		}
		out.WriteString(clause)
		text = text[end:]
	}
	return out.String()
}

// traditionalWords are the Traditional words a second conversion would spoil:
// 干擾 is not in the Simplified phrases, and 干 alone becomes 幹.
var traditionalWords = sync.OnceValue(func() map[string]bool {
	words := map[string]bool{}
	conversion := simplifiedToTraditional()
	for _, word := range conversion.phrases {
		for _, word := range []string{word, taiwanForms.Replace(word)} {
			if InChineseScript(word, "zh-Hans") {
				continue
			}
			if again, _ := conversion.convert(word); taiwanForms.Replace(again) != taiwanForms.Replace(word) {
				words[word] = true
			}
		}
	}
	return words
})

// convertAround converts text but for the words in keep, the longest first.
func convertAround(text string, keep map[string]bool, convert func(string) string) string {
	const longest = 8
	var out strings.Builder
	runes := []rune(text)
	start := 0
	for i := 0; i < len(runes); {
		n := min(longest, len(runes)-i)
		for n > 1 && !keep[string(runes[i:i+n])] {
			n--
		}
		if n > 1 {
			out.WriteString(convert(string(runes[start:i])))
			out.WriteString(string(runes[i : i+n]))
			start = i + n
		}
		i += max(n, 1)
	}
	out.WriteString(convert(string(runes[start:])))
	return out.String()
}

// InChineseScript reports whether text can be written in the script tag
// names, "zh-Hans" or "zh-Hant": it has no character of the other script
// alone. Text of characters both scripts have is in both.
func InChineseScript(text, tag string) bool {
	other := traditionalToSimplified()
	if chineseTagScript(tag, false) == "zh-Hant" {
		other = simplifiedToTraditional()
	}
	return !strings.ContainsFunc(text, func(r rune) bool { return other.only[r] })
}

// MandarinScript is the script main's tag names when it is Mandarin
// ("zh-Hant"), for the language model and what it writes. "" for Cantonese:
// told to write "Traditional Chinese", a model may put it into Mandarin.
func MandarinScript(main string) string {
	if Canonical(main) != "zh" {
		return ""
	}
	return ChineseScript(main, nil)
}

// WithChineseScript is the lang code main with script, "zh-Hans" or
// "zh-Hant", in its tag ("yue", "zh-Hant" → "yue-Hant"): how the settings
// keep the user's choice. main stays when script is "" or main is not
// Chinese.
func WithChineseScript(main, script string) string {
	c := Canonical(main)
	if script == "" || c != "zh" && c != "yue" {
		return main
	}
	return c + strings.TrimPrefix(script, "zh")
}

// ChineseWriter writes recognised speech and a language model's answers in
// the user's Chinese script. The zero value changes nothing.
type ChineseWriter struct {
	script string
	terms  *strings.Replacer
}

// NewChineseWriter is the writer of script, "zh-Hans" or "zh-Hant"; "" keeps
// text as it is. terms are the dictionary's: one written in script keeps its
// spelling where the conversion has another (台積電, not 臺積電).
func NewChineseWriter(script string, terms ...string) ChineseWriter {
	w := ChineseWriter{script: script}
	if script == "" {
		return w
	}
	var pairs []string
	for _, term := range terms {
		term = strings.TrimSpace(term)
		if utf8.RuneCountInString(term) < 2 || !strings.ContainsFunc(term, func(r rune) bool { return unicode.Is(unicode.Han, r) }) || !InChineseScript(term, script) {
			continue
		}
		for _, other := range []string{RenderChineseScript(term, script), RenderChineseScript(RenderChineseScript(term, "zh-Hans"), script)} {
			if other != term {
				pairs = append(pairs, other, term)
			}
		}
	}
	if len(pairs) > 0 {
		w.terms = strings.NewReplacer(pairs...)
	}
	return w
}

// Write is text in the writer's script. Text in another language stays as
// it is, or its kanji would be rewritten: said is the language the speech
// model reported, a code or an English name ("" when it did not), and
// Japanese is told by its characters either way.
func (w ChineseWriter) Write(text, said string) string {
	if w.script == "" || text == "" {
		return text
	}
	if c := spokenCode(said); c != "" && c != "zh" && c != "yue" || WrittenInJapanese(text) {
		return text
	}
	text = RenderChineseScript(text, w.script)
	if w.terms != nil {
		text = w.terms.Replace(text)
	}
	return text
}

// ChineseScript is the script Chinese speech in the language main is
// written in, "zh-Hans" or "zh-Hant", for a user who reads the languages
// reads, most preferred first; "" when main is not Chinese or nothing
// says. main's own script decides ("zh-Hant"), else the first Chinese
// language read: its script, else its region's (TW, HK and MO
// Traditional), else its usual one (Mandarin Simplified, Cantonese
// Traditional). A bare "zh" main language with no Chinese read leaves the
// script to the speech model.
func ChineseScript(main string, reads []string) string {
	if c := Canonical(main); c != "zh" && c != "yue" {
		return ""
	}
	if s := chineseTagScript(main, false); s != "" {
		return s
	}
	for _, tag := range reads {
		if c := Canonical(tag); c == "zh" || c == "yue" {
			return chineseTagScript(tag, true)
		}
	}
	return ""
}

func chineseTagScript(tag string, usual bool) string {
	subtags := strings.Split(strings.ToLower(strings.ReplaceAll(strings.TrimSpace(tag), "_", "-")), "-")
	region := ""
	for _, subtag := range subtags[1:] {
		switch subtag {
		case "hans":
			return "zh-Hans"
		case "hant":
			return "zh-Hant"
		}
		if len(subtag) == 2 && region == "" {
			region = subtag
		}
	}
	switch region {
	case "tw", "hk", "mo":
		return "zh-Hant"
	case "cn", "sg", "my":
		return "zh-Hans"
	}
	if !usual {
		return ""
	}
	if language, ok := Lookup(tag); ok && language.Script == "Hant" {
		return "zh-Hant"
	}
	return "zh-Hans"
}

// CanonicalChinese folds Traditional Chinese text to Simplified Chinese for
// comparisons. Other text stays unchanged.
func CanonicalChinese(text string) string {
	converted, _ := CanonicalChineseWithOffsets(text)
	return converted
}

// CanonicalChineseWithOffsets also returns, for each converted rune, the
// exclusive rune index of its source text in text.
func CanonicalChineseWithOffsets(text string) (string, []int) {
	if converted, ok := convertChineseScript(text, "Traditional-Simplified"); ok && utf8.RuneCountInString(converted) == utf8.RuneCountInString(text) {
		sourceEnds := make([]int, utf8.RuneCountInString(converted))
		for index := range sourceEnds {
			sourceEnds[index] = index + 1
		}
		return converted, sourceEnds
	}
	return traditionalToSimplified().convert(text)
}

func renderChineseConversion(text, transformID string, fallback *chineseConversion) string {
	if converted, ok := convertChineseScript(text, transformID); ok {
		return converted
	}
	converted, _ := fallback.convert(text)
	return converted
}

func newChineseConversion(characterPairs, phrasePairs string) *chineseConversion {
	conversion := &chineseConversion{
		characters: map[rune]rune{},
		only:       map[rune]bool{},
		phrases:    chineseDictionary(phrasePairs),
	}
	for line := range strings.Lines(characterPairs) {
		source, targets, _ := strings.Cut(strings.TrimSpace(line), "\t")
		target, _, _ := strings.Cut(targets, " ")
		sourceRunes, targetRunes := []rune(source), []rune(target)
		if len(sourceRunes) == 1 && len(targetRunes) == 1 {
			conversion.characters[sourceRunes[0]] = targetRunes[0]
			conversion.only[sourceRunes[0]] = !slices.Contains(strings.Fields(targets), source) && !strings.Contains(usualVariants, source)
		}
	}
	for phrase := range conversion.phrases {
		conversion.maxPhraseRunes = max(conversion.maxPhraseRunes, utf8.RuneCountInString(phrase))
	}
	return conversion
}

func (conversion *chineseConversion) convert(text string) (string, []int) {
	sourceRunes := []rune(text)
	var converted strings.Builder
	converted.Grow(len(text))
	sourceEnds := make([]int, 0, len(sourceRunes))
	for start := 0; start < len(sourceRunes); {
		replacement := ""
		sourceLength := 1
		for length := min(conversion.maxPhraseRunes, len(sourceRunes)-start); length > 1; length-- {
			if phrase, ok := conversion.phrases[string(sourceRunes[start:start+length])]; ok {
				replacement = phrase
				sourceLength = length
				break
			}
		}
		if replacement == "" {
			if character, ok := conversion.characters[sourceRunes[start]]; ok {
				replacement = string(character)
			} else {
				replacement = string(sourceRunes[start])
			}
		}
		converted.WriteString(replacement)
		for range utf8.RuneCountInString(replacement) {
			sourceEnds = append(sourceEnds, start+sourceLength)
		}
		start += sourceLength
	}
	return converted.String(), sourceEnds
}

func chineseDictionary(pairs string) map[string]string {
	dictionary := map[string]string{}
	for line := range strings.Lines(pairs) {
		line = strings.TrimSpace(line)
		source, targets, ok := strings.Cut(line, "\t")
		if !ok {
			continue
		}
		target, _, _ := strings.Cut(targets, " ")
		if source != "" && target != "" {
			dictionary[source] = target
		}
	}
	return dictionary
}

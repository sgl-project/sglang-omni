package voxtcore

import (
	"fmt"
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/dict"
)

// caseWords are written so in a part of Chinese speech, cleaned or kept as
// recognised: the recogniser writes "ios的api" and the 4B copies it.
var caseWords = []string{"API", "URL", "PR", "iOS"}

// rawCase is a part kept as recognised with the case of the user's terms
// restored, and of caseWords and HTTP verbs in Chinese speech.
func rawCase(text string, list []Term, chinese bool) string {
	words := make([]string, 0, len(list)+len(caseWords))
	for _, t := range list {
		if !commonWord(t.Term, text, chinese) {
			words = append(words, t.Term)
		}
	}
	if chinese {
		words = append(words, caseWords...)
		text = httpVerbs(text)
	}
	return dict.FixCase(text, words)
}

// httpVerb is an HTTP verb with the words around it that make it one.
var httpVerb = regexp.MustCompile(`(?i)(改成|换成)?\s*\b(get|post|put|patch|delete)\b(\s*(?:请求|接口|方法|调用))?`)

// listOpener ends the text before a verb that starts a list; 没用 and 有用 are other words ("没用get，post请求再说").
var listOpener = regexp.MustCompile(`^$|(?:^|[^没有])用$|支持$`)

// httpVerbs writes in capitals an HTTP verb in Chinese speech said as one:
// a request word after it ("用get请求") or 改成 or 换成 before it. The other
// verbs that stand bare in the same clause get capitals too ("get和post请求"),
// as do the items of a list that ends in that clause ("get、post、put请求"),
// and so does a bare verb set against it with 不是, or 是 opening its clause,
// in the same sentence ("不是put，改成post"). Elsewhere, or with Chinese right
// after them, the words are loan words ("我get了", "发了个post", "delete掉",
// "我没get，然后改成post", "我还是get，用post请求").
func httpVerbs(text string) string {
	ms := httpVerb.FindAllStringSubmatchIndex(text, -1)
	// a verb's clause; a list item followed only by a separator and the next verb is in the next verb's clause.
	// A comma also ends a clause ("我没get，post请求也不行"), so it joins only after a verb that opens its clause or follows a listOpener.
	in := make([]int, len(ms))
	for i := len(ms) - 1; i >= 0; i-- {
		in[i] = breakBefore(text, ms[i][4], clauseEnds)
		if i+1 < len(ms) {
			sep := strings.TrimSpace(text[ms[i][5]:ms[i+1][4]])
			before := strings.TrimSpace(text[in[i]:ms[i][4]])
			listed := listOpener.MatchString(before)
			if sep == "、" || (sep == "，" || sep == ",") && listed {
				in[i] = in[i+1]
			}
		}
	}
	clause, sentence := map[int]bool{}, map[int]bool{} // a verb in it is said as one
	for i, m := range ms {
		if m[2] >= 0 || m[6] >= 0 {
			clause[in[i]] = true
			sentence[breakBefore(text, m[4], sentenceEnds)] = true
		}
	}
	b := []byte(text)
	for i, m := range ms {
		before := strings.TrimSpace(text[breakBefore(text, m[4], clauseEnds):m[4]])
		contrast := before == "是" || strings.HasSuffix(before, "不是")
		if m[2] >= 0 || m[6] >= 0 || bare(text[m[5]:]) &&
			(clause[in[i]] || contrast && sentence[breakBefore(text, m[4], sentenceEnds)]) {
			copy(b[m[4]:m[5]], strings.ToUpper(text[m[4]:m[5]]))
		}
	}
	return string(b)
}

const (
	sentenceEnds = "。？！.?!\n"
	clauseEnds   = sentenceEnds + "，、；,;"
)

// breakBefore is where the sentence or clause (by its ends) holding byte i starts.
func breakBefore(text string, i int, ends string) int {
	return strings.LastIndexAny(text[:i], ends) + 1
}

// bare reports a verb followed by no Chinese word, or by 和 or 或 in a list.
func bare(rest string) bool {
	r, _ := utf8.DecodeRuneInString(strings.TrimLeft(rest, " "))
	return !unicode.Is(unicode.Han, r) || r == '和' || r == '或'
}

// takenBack is a correction cue: a term the speaker takes back may go.
var takenBack = regexp.MustCompile(`不对|不是|错了|等等|说错|我是说|(?i)\b(?:wait|no|oh no|I mean|actually|sorry)\b`)

// keptTerms is a cleaned part with the user's terms written as in the
// dictionary (F2, QUAL-01), or an error naming a term the part says and
// the answer left out (translated, respelled or dropped): the part is
// then kept as recognised. A term with a correction cue in the 50 bytes
// after it may go. Chinese speech also gets the case of caseWords and of
// HTTP verbs said as one.
func keptTerms(part, answer string, list []Term) (string, error) {
	words := make([]string, 0, len(list))
	for _, t := range list {
		word := commonWord(t.Term, part, isPredominantlyChinese(part))
		if i := dict.Index(part, t.Term); i >= 0 && !word && dict.Index(answer, t.Term) < 0 && !takenBack.MatchString(part[i:min(len(part), i+len(t.Term)+50)]) {
			return "", fmt.Errorf("refused: term dropped: %s", t.Term)
		}
		if !word {
			words = append(words, t.Term)
		}
	}
	if isPredominantlyChinese(part) {
		words = append(words, caseWords...)
		answer = httpVerbs(answer)
	}
	return dict.FixCase(answer, words), nil
}

// commonWord reports an all-capitals term that English speech says only in
// lower case: it is the common word ("how should I put it"), so its drop is
// not checked and its case is not restored.
func commonWord(term, text string, chinese bool) bool {
	return !chinese && strings.ToUpper(term) == term && strings.ToLower(term) != term && !strings.Contains(text, term)
}

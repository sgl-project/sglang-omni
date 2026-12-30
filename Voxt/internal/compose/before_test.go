package compose

import (
	"slices"
	"strings"
	"testing"
)

func TestSentenceEnds(t *testing.T) {
	for _, c := range []struct {
		text string
		want []int
	}{
		{"Hello there. How are", []int{12}},
		{"Hello there. How are you?", []int{12, 25}},
		{"版本 3.5 好了。再说", []int{len("版本 3.5 好了。")}},
		{"他说：“好。”然后走了", []int{len("他说：“好。”")}},
		{"Dr. Who", []int{3}},
		{"Line one\nline two", []int{8}},
		{"no end", nil},
	} {
		if got := SentenceEnds(c.text); !slices.Equal(got, c.want) {
			t.Errorf("SentenceEnds(%q) = %v, want %v", c.text, got, c.want)
		}
	}
}

// TestSentenceEndsOfOtherScripts: a sentence also ends at the marks of a
// script that has its own, after all of them and the closing quote.
func TestSentenceEndsOfOtherScripts(t *testing.T) {
	for _, c := range []struct {
		name      string
		sentences []string // the last one goes on
	}{
		{"English", []string{"Really?!", " “Go.”", " Then we left"}},
		{"English, marks after the quote", []string{"\"Are you coming?\",", " he asked (\"are you?\"):", " no"}},
		{"Chinese", []string{"真的？！", "好"}},
		{"Hindi", []string{"नमस्ते।", " आप कैसे हैं"}},
		{"Urdu", []string{"ہم کل ملیں گے۔", " کیا تم آؤ گے؟", " ہاں"}},
		{"Urdu, a full stop after the quote", []string{"اس نے پوچھا \"کیا تم آؤ گے؟\"۔", " پھر"}},
		{"an Urdu abbreviation", []string{"آج پی۔ٹی۔وی دیکھو"}},
		{"Arabic", []string{"قال: «هل أنت هنا؟»", " نعم؛", " أنا هنا"}},
		{"Arabic, a comma after the quote", []string{"\"هل ستأتي؟\"،", " سأل"}},
		{"Persian, a question about a question", []string{"گفت «کی؟»؟", " نه"}},
		{"Spanish, a full stop after the quote", []string{"Preguntó: «¿Vienes?».", " Luego se fue"}},
		{"Arabic, a quote at the end of the text", []string{"قال: «هل أنت هنا؟»", ""}},
		{"Arabic, a quote in a quote", []string{"قال: «سألت \"أين؟\"»", " ثم"}},
		{"Russian", []string{"Он сказал: «Иду.»", " “Она: «Да!»”", " и ушла"}},
		{"Burmese", []string{"နေကောင်းလား။", " ကောင်းတယ်"}},
		{"Khmer", []string{"សួស្តី។", " ខ្ញុំ"}},
		{"Khmer, etc.", []string{"ផ្លែប៉ោម ចេក ។ល។", " ខ្ញុំ"}},
		{"Amharic", []string{"ሰላም።", " እንዴት ነህ፧", " ደህና፤", " አመሰግናለሁ"}},
		{"Armenian", []string{"Բարև։", " Լավ եմ"}},
		{"Armenian, a time", []string{"Ժամը 10։30-ին։", " Լավ եմ"}},
		{"Danish, » opens a quote", []string{"Hvad?", "»Åh nej«"}},
		{"Hindi, the end of the text", []string{"नमस्ते।", " ठीक है।", ""}},
	} {
		text, want := "", []int(nil)
		for i, s := range c.sentences {
			text += s
			if i+1 < len(c.sentences) {
				want = append(want, len(text))
			}
		}
		if got := SentenceEnds(text); !slices.Equal(got, want) {
			t.Errorf("%s: SentenceEnds(%q) = %v, want %v", c.name, text, got, want)
		}
	}
}

// note (luojiaxuan): TestBefore: a block after the first says what <before> is in the system
// prompt and sends the cleaned text before it ahead of its input, in both
// prompt sets and with the user's own prompt; a block without it is the
// request of a whole dictation, byte for byte.
func TestBefore(t *testing.T) {
	for _, main := range []string{"en", "zh"} {
		for _, prompt := range []string{"", "Clean up my dictation."} {
			in := Input{Task: Transcribe, Cleanup: true, MainLanguage: main, TaskPrompt: prompt, Text: "How are you?"}
			whole, err := Build(in)
			if err != nil {
				t.Fatal(err)
			}
			in.Before = "Hello there."
			block, err := Build(in)
			if err != nil {
				t.Fatal(err)
			}
			if want := BeforeMessage("Hello there.", "How are you?"); block.User != want {
				t.Errorf("%s %q: user %q, want %q", main, prompt, block.User, want)
			}
			if !slices.Contains(block.Layers, "before") || slices.Contains(whole.Layers, "before") || !strings.Contains(block.System, "<before>") {
				t.Errorf("%s %q: layers %v and %v", main, prompt, whole.Layers, block.Layers)
			}
			in.Before = ""
			if again, _ := Build(in); again.System != whole.System || again.User != UserMessage("How are you?") {
				t.Errorf("%s %q: a request without Before changed", main, prompt)
			}
		}
	}
	tr, err := Build(Input{Task: Translate, TargetLanguage: "en", Text: "你好", Before: "x"})
	if err != nil || tr.User != UserMessage("你好") || strings.Contains(tr.System, "<before>") {
		t.Errorf("Translate took Before: %q", tr.User)
	}
}

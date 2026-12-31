package snippet

import (
	"strings"
	"testing"
	"unicode/utf8"
)

var list = []Snippet{
	{ID: "1", Trigger: "my email address", Text: "ruiling@example.com"},
	{ID: "2", Trigger: "my LinkedIn", Text: "https://www.linkedin.com/in/john-doe/"},
	{ID: "3", Trigger: "我的邮箱", Text: "ruiling@example.com"},
	{ID: "4", Trigger: "my email", Text: "short@example.com"},
	{ID: "5", Trigger: "sig", Text: "— Ruilin"},
}

func TestWhole(t *testing.T) {
	for _, tc := range []struct {
		text, want string
	}{
		{"My email address.", "1"},
		{"my linked in", "2"},
		{"  我的邮箱。", "3"},
		{"My email address is here", ""},
		{"", ""},
		{"...", ""},
	} {
		got, ok := Whole(tc.text, list)
		if ok != (tc.want != "") || ok && got.ID != tc.want {
			t.Errorf("Whole(%q) = %q, %v; want %q", tc.text, got.ID, ok, tc.want)
		}
	}
}

func TestExpand(t *testing.T) {
	for _, tc := range []struct {
		text, want string
	}{
		{"Send it to my email address, thanks.", "Send it to ruiling@example.com, thanks."},
		{"Here is My Linked-In: take a look", "Here is https://www.linkedin.com/in/john-doe/: take a look"},
		{"请发到我的邮箱，谢谢", "请发到 ruiling@example.com，谢谢"},
		// The longest trigger at a place wins over a shorter one it holds.
		{"my email address and my email", "ruiling@example.com and short@example.com"},
		// A Latin trigger does not cut a word.
		{"design signals", "design signals"},
		{"end with sig", "end with — Ruilin"},
		{"nothing here", "nothing here"},
	} {
		if got := Expand(tc.text, list); got != tc.want {
			t.Errorf("Expand(%q) = %q; want %q", tc.text, got, tc.want)
		}
	}
	if got := Expand("my email", nil); got != "my email" {
		t.Errorf("no snippets: %q", got)
	}
	// As the dictionary: every script that spaces its words matches whole
	// words (Cyrillic too), Chinese anywhere.
	ru := []Snippet{{ID: "r", Trigger: "мой адрес", Text: "ADDRESS"}}
	if got := Expand("вот мой адресат", ru); got != "вот мой адресат" {
		t.Errorf("a Cyrillic trigger cut a word: %q", got)
	}
	if got := Expand("вот мой адрес.", ru); got != "вот ADDRESS." {
		t.Errorf("a Cyrillic trigger as words: %q", got)
	}
}

// TestVowelSigns: the vowel signs of Hindi, Bengali, Burmese and other
// scripts are Unicode marks, not letters, yet they spell the word.
func TestVowelSigns(t *testing.T) {
	const address = "221B Baker Street"
	for _, tc := range []struct {
		name, trigger, text, want string
	}{
		{"Hindi", "मेरा पता", "मेरा पता भेजो", address + " भेजो"},
		{"Hindi, other vowels: my father comes tomorrow", "मेरा पता", "मेरे पिता कल आएंगे", "मेरे पिता कल आएंगे"},
		{"Hindi, a longer word", "मेरा नाम", "मेरा नामांकन हुआ", "मेरा नामांकन हुआ"},
		{"Hindi, a longer word that goes on with a letter", "मेरा पता", "मेरा पताका लाओ", "मेरा पताका लाओ"},
		{"Hindi, a longer word before", "राम", "श्रीराम बोले", "श्रीराम बोले"},
		{"Hindi, the nasal sign as speech models write it", "माँ का पता", "मां का पता", address},
		{"Hindi, without the dot", "मेरा फ़ोन", "मेरा फोन दो", address + " दो"},
		{"Hindi, with the dot", "मेरा फोन", "मेरा फ़ोन दो", address + " दो"},
		{"Hindi, without the visarga", "मेरा दुःख", "मेरा दुख है", address + " है"},
		{"Hindi, the dotted letter as one character", "मेरा फोन", "मेरा \u095eोन दो", address + " दो"},
		{"Punjabi, with the dot", "ਮੇਰਾ ਫੋਨ", "ਮੇਰਾ ਫ਼ੋਨ ਦਿਓ", address + " ਦਿਓ"},
		{"Bengali", "আমার ঠিকানা", "আমার ঠিকানা পাঠাও", address + " পাঠাও"},
		{"Bengali, without the nasal sign", "পাঁচ তারিখ", "পাচ তারিখ দাও", address + " দাও"},
		{"Bengali, a vowel sign as two characters", "আমার ফ\u09cbন", "আমার ফ\u09c7\u09beন দাও", address + " দাও"},
		{"Bengali, a trigger with the sign as two characters", "আমার ফ\u09c7\u09beন", "আমার ফ\u09cbন দাও", address + " দাও"},
		{"Tamil", "என் முகவரி", "என் முகவரி அனுப்பு", address + " அனுப்பு"},
		{"Burmese", "လိပ်စာ", "လိပ်စာ ပို့ပါ", address + " ပို့ပါ"},
		{"Thai, other vowels", "ที่บ้าน", "ที่บาน", "ที่บาน"},
		{"Thai, after a word that ends in a tone mark", "บ้านผม", "ที่บ้านผม", "ที่" + address},
		{"Thai, before a mark: how many came", "มาก", "มากี่คน", "มากี่คน"},
		{"Thai, without the silent sign", "อีเมล์ของฉัน", "อีเมลของฉัน", address},
		{"Thai, with the silent sign", "อีเมล", "อีเมล์ ครับ", address + " ครับ"},
		{"Thai, no space after a mark", "ไลน์", "ไลน์มาหาผม", address + "มาหาผม"},
		{"Thai, no space after a letter: a longer word", "บ้าน", "บ้านพัก", "บ้านพัก"},
		{"Lao, no space after a mark", "ທີ່ຢູ່", "ທີ່ຢູ່ຂອງຂ້ອຍ", address + "ຂອງຂ້ອຍ"},
		{"Khmer, no space after a mark", "ឈ្មោះ", "ឈ្មោះខ្ញុំ", address + "ខ្ញុំ"},
		{"Burmese, no space after a mark", "လိပ်စာ", "လိပ်စာပို့ပါ", address + "ပို့ပါ"},
		{"Arabic, a point left out", "شكرا", "شكراً لك", address + " لك"},
		{"Hebrew, points left out", "שלום", "אמר שָׁלוֹם לכולם", "אמר " + address + " לכולם"},
		{"Persian, a longer word", "نشانی", "نشانی\u200cها", "نشانی\u200cها"},
		{"Korean, letters for tears after it", "이메일", "내 이메일ㅠㅠ 보내줘", "내 " + address + "ㅠㅠ 보내줘"},
		{"Korean, a syllable in parts, a vowel too many", "가", "\u1100\u1161\u1161", "\u1100\u1161\u1161"},
		{"Korean, only that vowel", "\u1161", "\u1100\u1161\u1161", "\u1100\u1161\u1161"},
		{"French, the accents as characters of their own", "été", "cet e\u0301te\u0301 ici", "cet " + address + " ici"},
	} {
		s := []Snippet{{ID: "1", Trigger: tc.trigger, Text: address}}
		if got := Expand(tc.text, s); got != tc.want {
			t.Errorf("%s: Expand(%q) = %q; want %q", tc.name, tc.text, got, tc.want)
		}
		if _, whole := Whole(tc.text, s); whole != (tc.want == address) {
			t.Errorf("%s: Whole(%q) = %v", tc.name, tc.text, whole)
		}
	}
	l := List{Snippets: []Snippet{{ID: "1", Trigger: "मेरा पता", Text: address}}}
	if got := Check(l, Snippet{Trigger: "मेरे पिता", Text: "x"}); got != "" {
		t.Errorf("my father is taken by my address: %q", got)
	}
	// The rest of the text keeps its characters, also those that NFC changes.
	for _, c := range [][3]string{{"手\ufa10さんに", "会社の住所", "を送る。"}, {"ফ\u09c7\u09beন ", "আমার ঠিকানা", " ফ\u09c7\u09beন"}} {
		if got, want := Expand(c[0]+c[1]+c[2], []Snippet{{ID: "1", Trigger: c[1], Text: address}}), c[0]+address+c[2]; got != want {
			t.Errorf("Expand(%+q) = %+q; want %+q", c[0]+c[1]+c[2], got, want)
		}
	}
	// NFC writes a half note as a note head and a mark.
	if _, whole := Whole("\U0001d15e", l.Snippets); whole {
		t.Error("a half note is my address")
	}
}

func TestCheck(t *testing.T) {
	l := List{Snippets: list}
	for _, tc := range []struct {
		s    Snippet
		want string
	}{
		{Snippet{Trigger: "my phone", Text: "+1 555"}, ""},
		{Snippet{Trigger: " ,. ", Text: "x"}, ProblemNoTrigger},
		{Snippet{Trigger: "my phone", Text: "  "}, ProblemNoText},
		{Snippet{Trigger: "My Email Address!", Text: "x"}, ProblemTaken},
		{Snippet{ID: "1", Trigger: "my email address", Text: "new@example.com"}, ""}, // itself
		// A Chinese trigger matches inside words: two characters would go
		// off in everyday speech ("收货地址").
		{Snippet{Trigger: "地址", Text: "x"}, ProblemShort},
		{Snippet{Trigger: "邮 箱。", Text: "x"}, ProblemShort},
		{Snippet{Trigger: "我的地址", Text: "x"}, ""},
		{Snippet{Trigger: "QQ号", Text: "x"}, ""}, // whole words on its Latin side
		{Snippet{Trigger: "да", Text: "x"}, ""},  // Cyrillic: whole words
	} {
		if got := Check(l, tc.s); got != tc.want {
			t.Errorf("Check(%+v) = %q; want %q", tc.s, got, tc.want)
		}
	}
}

func TestStoredForm(t *testing.T) {
	data, err := List{Snippets: list[:1]}.Marshal()
	if err != nil {
		t.Fatal(err)
	}
	back, err := Unmarshal(data)
	if err != nil || len(back.Snippets) != 1 || back.Snippets[0] != list[0] {
		t.Fatalf("%s → %+v, %v", data, back, err)
	}
}

func TestMark(t *testing.T) {
	got, marked := Mark("send it to my email address, or my email. design sig", list)
	if want := "send it to ⟦my email address⟧, or ⟦my email⟧. design ⟦sig⟧"; got != want {
		t.Errorf("Mark = %q, want %q", got, want)
	}
	if len(marked) != 3 || marked[0].ID != "1" || marked[1].ID != "4" || marked[2].ID != "5" {
		t.Errorf("marked %+v", marked)
	}
	if got, marked := Mark("nothing here", list); got != "nothing here" || len(marked) != 0 {
		t.Errorf("Mark without a trigger = %q, %+v", got, marked)
	}
}

// TestRestore: what a language model may do to the marks.
func TestRestore(t *testing.T) {
	_, marked := Mark("请发到我的邮箱，或者 my linked in", list)
	for _, tc := range []struct {
		name, cleaned, want string
	}{
		{"kept", "请发到⟦我的邮箱⟧，或者 ⟦my linked in⟧。", "请发到 ruiling@example.com，或者 https://www.linkedin.com/in/john-doe/。"},
		{"kept, written differently", "请发到⟦我的邮箱⟧，或者 ⟦My LinkedIn⟧。", "请发到 ruiling@example.com，或者 https://www.linkedin.com/in/john-doe/。"},
		// The model changed what the marks hold: their place tells.
		{"changed inside", "请发到⟦我的电子邮箱⟧，或者 ⟦领英⟧。", "请发到 ruiling@example.com，或者 https://www.linkedin.com/in/john-doe/。"},
		// The model dropped the marks but kept the words.
		{"unmarked", "请发到我的邮箱，或者 my LinkedIn。", "请发到 ruiling@example.com，或者 https://www.linkedin.com/in/john-doe/。"},
		// One mark lost and one changed: the changed one cannot be placed.
		{"lost one", "请发到我的电子邮箱，或者 ⟦领英⟧。", "请发到我的电子邮箱，或者 领英。"},
		{"stray mark", "请发到⟦我的邮箱，或者 my LinkedIn。", "请发到 ruiling@example.com，或者 https://www.linkedin.com/in/john-doe/。"},
	} {
		if got := Restore(tc.cleaned, marked, list); got != tc.want {
			t.Errorf("%s: Restore(%q) = %q, want %q", tc.name, tc.cleaned, got, tc.want)
		}
	}
	// Only the snippets said are restored: a trigger the model wrote
	// itself stays as written.
	if got := Restore("请发到⟦我的邮箱⟧，my email address 也行", marked, marked); got != "请发到 ruiling@example.com，my email address 也行" {
		t.Errorf("Restore of a trigger not said = %q", got)
	}
	// A snippet's text is not searched for triggers again.
	own := []Snippet{{ID: "a", Trigger: "my sign off", Text: "Thanks, sig"}, {ID: "b", Trigger: "sig", Text: "— R"}}
	_, m := Mark("my sign off", own)
	if got := Restore("⟦My sign-off⟧", m, own); got != "Thanks, sig" {
		t.Errorf("Restore inside a snippet = %q", got)
	}
}

// TestFit: a snippet ending in punctuation before more loses its own,
// marked or not; elsewhere it keeps it.
func TestFit(t *testing.T) {
	intro := []Snippet{{ID: "i", Trigger: "插入自我介绍", Text: "我是睿临，在做语音输入。"}, {ID: "s", Trigger: "sign off", Text: "Best,"},
		{ID: "l", Trigger: "the link", Text: "https://example.com/x."}, {ID: "e", Trigger: "and so on", Text: "etc."},
		{ID: "h", Trigger: "wait a sec", Text: "Hold on..."}, {ID: "w", Trigger: "say wow", Text: "Wow!"}}
	for _, tc := range []struct{ text, want string }{
		{"先插入自我介绍，然后聊项目", "先我是睿临，在做语音输入，然后聊项目"},
		{"先插入自我介绍。", "先我是睿临，在做语音输入。"},
		{"插入自我介绍 然后聊项目", "我是睿临，在做语音输入。 然后聊项目"},
		{"插入自我介绍", "我是睿临，在做语音输入。"},
		{"thanks, sign off.", "thanks, Best."},
		{"here is the link.", "here is https://example.com/x."},
		{"apples, pears and so on.", "apples, pears etc."},
		{"wait a sec.", "Hold on..."},
		{"wait a sec, then go", "Hold on..., then go"},
		{"say wow.", "Wow!."}, // another closing mark stays
		{"sign off and so on", "Best, etc."},
	} {
		if got := Expand(tc.text, intro); got != tc.want {
			t.Errorf("Expand(%q) = %q; want %q", tc.text, got, tc.want)
		}
	}
	marked, m := Mark("先插入自我介绍然后聊项目", intro)
	if got := Restore(marked, m, intro); got != "先我是睿临，在做语音输入。然后聊项目" {
		t.Errorf("Restore, no punctuation after: %q", got)
	}
	if got := Restore("先⟦插入自我介绍⟧，然后聊项目。", m, intro); got != "先我是睿临，在做语音输入，然后聊项目。" {
		t.Errorf("Restore before a comma: %q", got)
	}
	if got := Restore("先⟦插入的自我介绍⟧，然后聊项目。", m, intro); got != "先我是睿临，在做语音输入，然后聊项目。" {
		t.Errorf("Restore by place, before a comma: %q", got)
	}
}

// FuzzRestore: whatever the model answers, Restore does not panic and
// leaves no mark behind.
func FuzzRestore(f *testing.F) {
	for _, s := range [][2]string{
		{"请发到我的邮箱，或者 my linked in", "请发到⟦我的邮箱⟧，或者 ⟦领英⟧。"},
		{"my email address and sig", "⟦⟦my email⟧ address⟧ and ⟧sig⟦"},
		{"sig", "⟦"},
	} {
		f.Add(s[0], s[1])
	}
	f.Fuzz(func(t *testing.T, spoken, answer string) {
		if !utf8.ValidString(spoken) || !utf8.ValidString(answer) {
			return // a model's answer is text
		}
		marked, m := Mark(spoken, list)
		if Restore(marked, m, list) != Expand(spoken, list) {
			t.Errorf("Restore(Mark(%q)) is not Expand", spoken)
		}
		if got := Restore(answer, m, list); strings.Contains(got, Open) || strings.Contains(got, Close) {
			t.Errorf("Restore(%q) = %q", answer, got)
		}
	})
}

// A trigger does not run over the end of a sentence: "my." and "Email
// me" are two sentences, not "my email" (review of #4456). Punctuation
// inside a sentence, a dot inside a word, still match.
func TestSentenceEnd(t *testing.T) {
	for _, tc := range []struct {
		text, want string
	}{
		{"That one is my. Email me later.", "That one is my. Email me later."},
		{"Is it my? Email me.", "Is it my? Email me."},
		{"Mine!\nEmail address soon", "Mine!\nEmail address soon"},
		{"说我的。邮箱发你", "说我的。邮箱发你"},
		{"Check my email, please.", "Check short@example.com, please."},
		{"Check my, email address.", "Check ruiling@example.com."},
	} {
		if got := Expand(tc.text, list); got != tc.want {
			t.Errorf("Expand(%q) = %q; want %q", tc.text, got, tc.want)
		}
	}
	if s, ok := Whole("My. Email.", list); ok {
		t.Errorf("Whole over two sentences = %q", s.ID)
	}
	if s, ok := Whole("My email.", list); !ok || s.ID != "4" {
		t.Errorf("Whole(My email.) = %q, %v", s.ID, ok)
	}
	dotted := []Snippet{{ID: "v", Trigger: "v1.2 notes", Text: "NOTES"}}
	if got := Expand("see v1.2 notes", dotted); got != "see NOTES" {
		t.Errorf("a dot inside a word: %q", got)
	}
}

// Dictation is written in the script the user reads (lang.ChineseScript),
// so a trigger saved in the other one still matches, both ways.
func TestChineseScripts(t *testing.T) {
	simplified := []Snippet{{ID: "s", Trigger: "我的邮箱地址", Text: "简"}}
	traditional := []Snippet{{ID: "t", Trigger: "我的郵箱地址", Text: "繁"}}
	for _, tc := range []struct {
		text string
		list []Snippet
		want string
	}{
		{"發到我的郵箱地址。", simplified, "發到简。"},
		{"发到我的邮箱地址。", traditional, "发到繁。"},
		{"发到我的邮箱地址。", simplified, "发到简。"},
	} {
		if got := Expand(tc.text, tc.list); got != tc.want {
			t.Errorf("Expand(%q, %s) = %q; want %q", tc.text, tc.list[0].Trigger, got, tc.want)
		}
	}
	if s, ok := Whole("我的郵箱地址", simplified); !ok || s.ID != "s" {
		t.Errorf("Whole in Traditional = %q, %v", s.ID, ok)
	}
}

// TestPlace: a snippet keeps its words; where it meets the text it loses
// the spaces at its ends and gets one between Chinese and Latin text,
// as the clean-up writes it. Japanese gets none.
func TestPlace(t *testing.T) {
	saved := []Snippet{
		{ID: "e", Trigger: "我的邮箱", Text: "  zhao@example.com "},
		{ID: "s", Trigger: "签名档", Text: "高睿临 Ruilin\n"},
		{ID: "n", Trigger: "my name", Text: "高睿临"},
		{ID: "h", Trigger: "我的推特", Text: "@zhao"},
		{ID: "j", Trigger: "メール", Text: "zhao@example.com"},
	}
	for _, tc := range []struct{ text, want string }{
		{"请发到我的邮箱，谢谢", "请发到 zhao@example.com，谢谢"},
		{"我的邮箱就行", "zhao@example.com 就行"},
		{"发到 我的邮箱 就行", "发到 zhao@example.com 就行"},
		{"Send it to 我的邮箱.", "Send it to zhao@example.com."},
		{"回复我的邮箱", "回复 zhao@example.com"},
		{"关注我的推特吧", "关注 @zhao 吧"},
		{"I am my name, hi", "I am 高睿临, hi"},
		{"最后加签名档谢谢", "最后加高睿临 Ruilin\n谢谢"},
		{"メールに送って", "zhao@example.comに送って"},
	} {
		if got := Expand(tc.text, saved); got != tc.want {
			t.Errorf("Expand(%q) = %q; want %q", tc.text, got, tc.want)
		}
	}
	_, said := Mark("请发到我的邮箱", saved)
	if got := Restore("请发到⟦我的邮箱⟧。", said, said); got != "请发到 zhao@example.com。" {
		t.Errorf("Restore = %q", got)
	}
	if got := Alone("  zhao@example.com \n"); got != "zhao@example.com" {
		t.Errorf("Alone = %q", got)
	}
}

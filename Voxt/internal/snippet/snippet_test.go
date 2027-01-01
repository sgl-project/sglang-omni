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
	// A trigger in both scripts is held to whole words only at its Latin end.
	mixed := []Snippet{{ID: "m", Trigger: "我的LinkedIn", Text: "LINK"}, {ID: "e", Trigger: "email地址", Text: "ADDRESS"}}
	for _, tc := range []struct{ text, want string }{
		{"发给Tom我的LinkedIn链接", "发给Tom LINK 链接"},
		{"发到email地址Tom会看", "发到 ADDRESS Tom会看"},
		{"我的LinkedIns", "我的LinkedIns"},
		{"Gemail地址", "Gemail地址"},
	} {
		if got := Expand(tc.text, mixed); got != tc.want {
			t.Errorf("Expand(%q) = %q; want %q", tc.text, got, tc.want)
		}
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
		// A Latin word beside the trigger does not run into the address.
		{"发给Tom我的邮箱", "发给Tom zhao@example.com"},
		{"我的邮箱Tom知道", "zhao@example.com Tom知道"},
		{"トムのiPhoneメールです", "トムのiPhone zhao@example.comです"},
		{"关注@我的邮箱", "关注@zhao@example.com"},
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

// A trigger with a full stop or another mark inside was saved and never
// found, not even when it was dictated as it is written.
func TestTriggerWithAMarkInside(t *testing.T) {
	for _, c := range []struct{ trigger, text, want string }{
		{"Dr. Lee's address", "Dr. Lee's address.", "X."},
		{"Dr. Lee's address", "Send it to Dr. Lee's address, please.", "Send it to X, please."},
		{"Dr Lee's address", "Send it to Dr. Lee's address.", "Send it to X."},
		{"Dr. Lee's address", "Send it to Dr Lee's address.", "Send it to X."},
		{"U.S. office", "Call the U.S. office.", "Call the X."},
		{"Acme Inc. address", "Write to the Acme Inc. address.", "Write to the X."},
		{"您好！欢迎语", "先发您好！欢迎语，再说别的", "先发 X，再说别的"},
		// Two sentences are still no trigger written as one.
		{"Lee's email", "It is Dr. Lee's. Email me.", "It is Dr. Lee's. Email me."},
		{"my email", "Is it my? Email me.", "Is it my? Email me."},
	} {
		snippets := []Snippet{{ID: "1", Trigger: c.trigger, Text: "X"}}
		if got := Expand(c.text, snippets); got != c.want {
			t.Errorf("Expand(%q) with %q = %q, want %q", c.text, c.trigger, got, c.want)
		}
		if _, ok := Whole(c.trigger, snippets); !ok {
			t.Errorf("Whole(%q) is not its snippet", c.trigger)
		}
	}
}

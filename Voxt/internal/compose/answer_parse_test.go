package compose

import (
	"strings"
	"testing"
)

func TestParseAnswer(t *testing.T) {
	for _, tc := range []struct {
		text string
		want Answer
		ok   bool
	}{
		{`{"title":"Update","content":"Ships Friday."}`, Answer{"Update", "Ships Friday."}, true},
		{"```json\n{\"title\": \" **Update** \", \"content\": \"Line 1\\nLine 2\"}\n```", Answer{"Update", "Line 1\nLine 2"}, true},
		{`Sure! {"title":"T","content":"x {y} z"} hope it helps`, Answer{"T", "x {y} z"}, true},
		{`{"title":"T","content":"No image was provided.<|tool_call|>internal"}`, Answer{"T", "No image was provided."}, true},
		{`{"title":"T","content":"<|im_start|>assistant\nVisible answer<|im_end|>"}`, Answer{"T", "Visible answer"}, true},
		{`{"title":"T","content":"Visible<|endoftext|>"}`, Answer{"T", "Visible"}, true},
		{`{"title":"T","content":"Visible</think>"}`, Answer{"T", "Visible"}, true},
		{`{"title":"T","content":"Visible<channel|>"}`, Answer{"T", "Visible"}, true},
		{`{"title":"T","content":"a <"}`, Answer{"T", "a <"}, true},
		{`{"title":"T","content":"  "}`, Answer{Title: "T"}, true},
		{`{"title":"T","text":"x"}`, Answer{}, false},
		{`{"title":"T"`, Answer{}, false},
		{"just text", Answer{}, false},
		{`{bad} {"content":"second"}`, Answer{Content: "second"}, true},
	} {
		got, ok := ParseAnswer(tc.text)
		if ok != tc.ok || got != tc.want {
			t.Errorf("ParseAnswer(%q) = %+v %v", tc.text, got, ok)
		}
	}
}

func TestPartialAnswer(t *testing.T) {
	full := `{"title": "周五发布", "content": "大家好：\n- VoxtNew \"0.1\" 周五发布 \ud83d\ude80 \u4f60"}`
	var last Answer
	for i := 1; i <= len(full); i++ {
		a := PartialAnswer(full[:i])
		if !strings.HasPrefix(full, full[:i]) || len(a.Content) < len(last.Content) && !strings.HasPrefix(last.Content, a.Content) {
			t.Fatalf("at %d: %+v after %+v", i, a, last)
		}
		if strings.ContainsRune(a.Content, '\ufffd') {
			t.Fatalf("at %d: a broken rune in %q", i, a.Content)
		}
		last = a
	}
	if last.Title != "周五发布" || last.Content != "大家好：\n- VoxtNew \"0.1\" 周五发布 🚀 你" {
		t.Errorf("final %+v", last)
	}
	for text, want := range map[string]Answer{
		"":                            {},
		"Plain text answer":           {Content: "Plain text answer"},
		"Answer<|tool_call|>internal": {Content: "Answer"},
		"Answer<|tool_":               {Content: "Answer"},
		"Answer<th":                   {Content: "Answer"},
		"a <|x":                       {Content: "a <|x"},
		`{"title":"T","content":"A\u003cthink\u003eprivate\u003c/think\u003e"}`:             {Title: "T", Content: "A"},
		`{"title":"T<|tool_call|>x","content":"Visible"}`:                                   {Title: "T", Content: "Visible"},
		`<think>private</think>{"title":"T","content":"Visible"}`:                           {Title: "T", Content: "Visible"},
		`<|channel>private<channel|>{"title":"T","content":"Visible"}`:                      {Title: "T", Content: "Visible"},
		"<|im_start|>assistant\nVisible answer<|im_end|>":                                   {Content: "Visible answer"},
		"<|im_start|>assistant\n{\"title\":\"T\",\"content\":\"Visible answer\"}<|im_end|>": {Title: "T", Content: "Visible answer"},
		"Visible<|endoftext|>":           {Content: "Visible"},
		"Visible</think>":                {Content: "Visible"},
		"Visible<channel|>":              {Content: "Visible"},
		"Use <b>bold</b>":                {Content: "Use <b>bold</b>"},
		"```":                            {},
		"```json\n{\"title\":\"T\",\"co": {Title: "T"},
		`{"content":"a\`:                 {Content: "a"},
		`{"content": "x", "title": "`:    {Content: "x"},
	} {
		if got := PartialAnswer(text); got != want {
			t.Errorf("PartialAnswer(%q) = %+v", text, got)
		}
	}
}

func TestPartialAnswerControlMarkupPrefixes(t *testing.T) {
	full := "Answer<think>private</think>Visible"
	for i := 1; i <= len(full); i++ {
		got := PartialAnswer(full[:i]).Content
		if strings.Contains(got, "<") || strings.Contains(got, "private") {
			t.Fatalf("at %d: control markup in %q", i, got)
		}
	}
	if got := PartialAnswer(full).Content; got != "AnswerVisible" {
		t.Fatalf("final %q", got)
	}
}

func TestClean(t *testing.T) {
	for _, tc := range []struct{ out, in, want string }{
		{"  Hello.  ", "hello", "Hello."},
		{"<input>\nHello.\n</input>", "hello", "Hello."},
		{`"Hello."`, "hello", "Hello."},
		{"“你好。”", "你好", "你好。"},
		{`"Hello," she said, "bye."`, "x", `"Hello," she said, "bye."`},
		{`"Quoted."`, `"quoted"`, `"Quoted."`},
		{"", "x", ""},
		{"No image was provided.<|tool_call|>{\"name\":\"view_image\"}<|im_end|>", "help me explain this picture", "No image was provided."},
		{"Answer<think>private</think>", "x", "Answer"},
		{"<|im_start|>assistant\nVisible answer<|im_end|>", "x", "Visible answer"},
		{"Visible<|endoftext|>", "x", "Visible"},
		{"Visible</think>", "x", "Visible"},
		{"Visible<channel|>", "x", "Visible"},
		{"Answer<|tool_", "x", "Answer<|tool_"},
		{"a <|x", "x", "a <|x"},
		{"a <", "x", "a <"},
		{"Use <b>bold</b> and 2 < 3.", "format this as HTML", "Use <b>bold</b> and 2 < 3."},
		// Only Transcribe's clean-up asks for <output> tags: a Rewrite
		// or Translate answer whose text itself has them (HTML it was
		// asked for) keeps them.
		{"Use <output>result</output> for results.", "format this as HTML", "Use <output>result</output> for results."},
	} {
		if got := Clean(tc.out, tc.in); got != tc.want {
			t.Errorf("Clean(%q) = %q, want %q", tc.out, got, tc.want)
		}
	}
}

func TestPartialClean(t *testing.T) {
	for _, tc := range []struct{ out, in, want string }{
		{"Answer<th", "x", "Answer"},
		{"<|im_start|>assistant\nVisible answer<|im_end|>", "x", "Visible answer"},
		{"<|im_start|>assistant", "x", ""},
		{"Visible<|endoftext|>", "x", "Visible"},
		{"Visible<|endo", "x", "Visible"},
		{"Visible</think>", "x", "Visible"},
		{"Visible</th", "x", "Visible"},
		{"Visible<channel|>", "x", "Visible"},
		{"Visible<channel", "x", "Visible"},
		{"Answer<|tool_", "x", "Answer"},
		{"a <|x", "x", "a <|x"},
		{"Use <b>bold</b>", "format this as HTML", "Use <b>bold</b>"},
	} {
		if got := PartialClean(tc.out, tc.in); got != tc.want {
			t.Errorf("PartialClean(%q) = %q, want %q", tc.out, got, tc.want)
		}
	}
}

// TestCleanOutput: the Transcribe clean-up's contract — only the
// <output> tags' content, never the model's commentary about its edits
// (#4086); text that has the tags because the user said them keeps
// them, less one outermost pair the model wrapped it in.
func TestCleanOutput(t *testing.T) {
	for _, tc := range []struct {
		out, in, want string
		custom        bool
	}{
		{"  Hello.  ", "hello", "Hello.", false},
		{"<output>\nHello.\n</output>", "hello", "Hello.", false},
		{"<output>\nHello.\n</output>\n\nI removed the filler “um”.", "hello", "Hello.", false},
		{"Here you go: <output>Hello.</output> Hope it helps.", "hello", "Hello.", false},
		{"<output>\n算计算量（FLOPs）—— 用 bf16 算和 int8 有区别吗？\n</output>\n\n清理时删掉了“就是说”。", "x", "算计算量（FLOPs）—— 用 bf16 算和 int8 有区别吗？", false},
		{"<output>\nHello.", "hello", "Hello.", false}, // cut short: the rest is the text
		{"<output></output>", "hello", "", false},
		{"<output>“你好。”</output>", "你好", "你好。", false},
		// The tags were in the input itself (dictated literally): the
		// answer is used as it is…
		{`use <output> and </output> here`, "use <output> and </output> here", `use <output> and </output> here`, false},
		{"<output>a</output><output>b</output>", "<output>a</output><output>b</output>", "<output>a</output><output>b</output>", false},
		// …but a contract-abiding model wrapped it in one more pair:
		// exactly that pair goes.
		{"<output>use <output> and </output> here</output>", "use <output> and </output> here", "use <output> and </output> here", false},
		// A tag-less answer to the built-in contract keeps only the
		// cleaned text's span: the contract allows nothing around it,
		// so the model's deliberation before or after goes (#4086).
		// The reply has the reported shape: deliberation in English
		// with quoted input fragments, blank lines, then the cleaned
		// text.
		{"Let me look at this again. \"初稿\" might be a mishearing - I want to double-check. The speaker could mean \"初稿\" as in a first draft, or it might be something else entirely. I will keep it as written since I cannot decide.\n\nAlso \"不不需要\" reads like a repeated word - \"不，不需要\" should become \"不需要\".\n\n我们周五要交方案初稿。就是虽然说时间有点紧，但我觉得不需要再等一个 sprint。",
			"我们周五要交方案初稿。就是虽然说时间有点紧，但我觉得不不需要再等一个 sprint。",
			"我们周五要交方案初稿。就是虽然说时间有点紧，但我觉得不需要再等一个 sprint。", false},
		{"We need to ship the release on Friday and tell the team tomorrow. I removed the filler \"uh\" and kept the rest of the sentence as it was, changing only its punctuation.",
			"we need to ship the release on friday, uh, and tell the team tomorrow",
			"We need to ship the release on Friday and tell the team tomorrow.", false},
		// …near the input's length or far past it, and even a finished
		// deliberation sentence before the cleaned text.
		{"Let me look at this again. The release is Friday.", "the release is friday. tell the quality team", "The release is Friday.", false},
		// A short dictation is covered the same way: the deliberation
		// before or after the cleaned text goes…
		{"Let me look at this again. Hello.", "hello", "Hello.", false},
		{"Hello. I fixed the typo.", "hello", "Hello.", false},
		// …down to an exact short cleaned answer (Hi., Yes., 你好。)…
		{"Let me look at this again. Hi.", "hi", "Hi.", false},
		{"Let me look at this again. Yes.", "yes", "Yes.", false},
		{"Let me look at this again. 你好。", "你好", "你好。", false},
		// …while a connector that is not the input (OK, 嗯) does not
		// anchor, so it cannot shield the deliberation after it…
		{"OK. Let me think once more. 我们周五要交方案初稿。",
			"我们周五要交方案初稿。就是虽然说时间有点紧，但我觉得不不需要再等一个 sprint。",
			"我们周五要交方案初稿。", false},
		// …and one next to the cleaned text stays with it.
		{"嗯。我们周五要交方案初稿。",
			"我们周五要交方案初稿。就是虽然说时间有点紧，但我觉得不不需要再等一个 sprint。",
			"嗯。我们周五要交方案初稿。", false},
		// …while a legitimate short answer keeps its added words when
		// nothing anchors the input (there is nothing to trim to).
		{"Hello world.", "hello", "Hello world.", false},
		// Near the input's own length the answer is trusted as it is…
		{"我们周五要交方案初稿。就是虽然说时间有点紧，但我觉得不需要再等一个 sprint。",
			"我们周五要交方案初稿。就是虽然说时间有点紧，但我觉得不不需要再等一个 sprint。",
			"我们周五要交方案初稿。就是虽然说时间有点紧，但我觉得不需要再等一个 sprint。", false},
		// …and so is a wholesale rewrite nothing like the input: no
		// sentence is the cleaned text, so there is nothing to trim to.
		{"我们的周五发布计划已经定下来了。这次改动比较大，涉及转录、改写和设置三个页面。下周先内部试用一周，没有问题再对外发布。",
			"the quick brown fox jumps over the lazy dog near the river bank",
			"我们的周五发布计划已经定下来了。这次改动比较大，涉及转录、改写和设置三个页面。下周先内部试用一周，没有问题再对外发布。", false},
		// With the user's own prompt (Output.Custom), the prompt owns
		// the output shape — a heading, an expansion, a translation —
		// and the answer is used as it is.
		{"Our launch is Friday. The team should prepare the release notes and confirm the build before sharing it with customers.",
			"our launch is friday",
			"Our launch is Friday. The team should prepare the release notes and confirm the build before sharing it with customers.", true},
		{"Release plan. Our launch is Friday. The team should prepare the release notes and confirm the build before sharing it with customers.",
			"our launch is friday",
			"Release plan. Our launch is Friday. The team should prepare the release notes and confirm the build before sharing it with customers.", true},
		{"我们的周五发布计划已经定下来了。这次改动比较大，涉及转录、改写和设置三个页面。下周先内部试用一周，没有问题再对外发布。",
			"the quick brown fox jumps over the lazy dog near the river bank",
			"我们的周五发布计划已经定下来了。这次改动比较大，涉及转录、改写和设置三个页面。下周先内部试用一周，没有问题再对外发布。", true},
	} {
		if got := CleanOutput(tc.out, tc.in, tc.custom); got != tc.want {
			t.Errorf("CleanOutput(%q, custom %v) = %q, want %q", tc.out, tc.custom, got, tc.want)
		}
	}
}

// TestNumbersInDigitsWithoutTags: the clean-up writes spoken numbers in
// digits, which the input does not have. In an answer without the tags, a
// first or last sentence that is mostly a number is cleaned text all the same,
// and so are the items of a list. What the model says about the numbers is not,
// nor is the number with which it answers a dictated question.
func TestNumbersInDigitsWithoutTags(t *testing.T) {
	for _, tc := range []struct{ in, out string }{
		{"the server is back up. call me at four one five, five five five, zero one three two", "The server is back up. Call me at 415-555-0132."},
		{"please call the help line. eight hundred, five five five, zero one nine nine", "Please call the help line. 800-555-0199."},
		{"here is my number. four one five, five five five, zero one three two", "Here is my number.\n\n415-555-0132."},
		{"our internet is fast now. five hundred megabits per second", "Our internet is fast now. 500 Mbps."},
		{"take ibuprofen. four hundred milligrams", "Take ibuprofen. 400 mg."},
		{"can we meet tomorrow? half past nine", "Can we meet tomorrow? 9:30 AM."},
		{"what's the budget five thousand", "What's the budget?\n5000."},
		{"how long is the hike two and a half miles", "How long is the hike? 2.5 miles."},
		{"明天的会改时间了。改到下午三点半。", "明天的会改时间了。改到 15:30。"},
		{"牙医约在周五。四点二十。", "牙医约在周五。16:20。"},
		{"车到站了。二十点十五。", "车到站了。20:15。"},
		{"新电脑到了。一共嗯花了一万两千五百块。", "新电脑到了。一共花了 12500 块。"},
		{"这个月销量又涨了。涨了百分之二十七。", "这个月销量又涨了。涨了 27%。"},
		{"门禁密码换了。是四七二九。", "门禁密码换了。是 4729。"},
		{"我到家了。我住十二楼三号。", "我到家了。我住 12 楼 3 号。"},
		{"接口变慢了。延迟是五百毫秒。", "接口变慢了。延迟是 500ms。"},
		{"孩子发烧了。体温三十九度二。", "孩子发烧了。体温 39.2°C。"},
		{"二战是哪年结束的，一九四五年", "二战是哪年结束的？1945 年。"},
		{"這台多少錢兩萬", "這台多少錢？20000。"},
		{"会議の時間が変わりました。十時半です", "会議の時間が変わりました。10:30です。"},
		{"会議の時間が変わりました。十時半です", "会議の時間が変わりました。１０：３０です。"},
		{"蛋糕烤好了。加三分之二杯糖。", "蛋糕烤好了。加 2/3 杯糖。"},
		{"我去过他家了。敲了二十一下。", "我去过他家了。敲了 21 下。"},
		{"下午两点半开会。记得带上签好的合同。", "14:30 开会。记得带上签好的合同。"},
		{"十月一号到七号放假。出门记得提前订票。", "10 月 1 日至 7 日放假。出门记得提前订票。"},
		{"call me at four one five, five five five, zero one three two. the server is back up", "Call me at 415-555-0132. The server is back up."},
		// The text beside the number has one that looks like it.
		{"这台冰箱的价格是一千二百五十元。定金二百五十元。", "这台冰箱的价格是 1250 元。\n\n定金 250 元。"},
		{"the last one changed. it's four one one seven", "The last 1 changed. It's 4117."},
		{"two numbers for you. four one five five five five oh one three two. four one five five five five oh one nine nine", "Two numbers for you. 415-555-0132. 415-555-0199."},
		// Lists.
		{"明天要买可乐五瓶、苹果两个、牛肉两斤。", "明天要买：\n- 可乐 5 瓶\n- 苹果 2 个\n- 牛肉 2 斤"},
		{"牛奶十五盒，鸡蛋五个，面粉五袋", "牛奶 15 盒\n\n鸡蛋 5 个\n\n面粉 5 袋"},
		{"这三个月的电费三百二、四百一十五、二百九十八", "这三个月的电费：\n1. 320 元\n2. 415 元\n3. 298 元"},
		{"backup codes are four four one nine two, seven zero three one eight, and nine two two six five", "Backup codes are:\n- 44192\n- 70318\n- 92265"},
		{"write these down one hundred and fifty dollars ten dollars five hundred dollars fifteen hundred dollars one thousand dollars one hundred and five dollars", "Write these down:\n$150\n$10.00\n$500\n$1,500\n$1,000\n$105"},
	} {
		if got := CleanOutput(tc.out, tc.in, false); got != tc.out {
			t.Errorf("CleanOutput(%q) = %q, want it whole", tc.out, got)
		}
		if got := PartialOutput(tc.out, tc.in, false); got != tc.out {
			t.Errorf("PartialOutput(%q) = %q, want it whole", tc.out, got)
		}
	}
	const phone = "Call me at 415-555-0132."
	if got := PartialOutput(phone, "call me at four one five, five five five, zero one three two", false); got != phone {
		t.Errorf("the draft of a finished sentence = %q, want %q", got, phone)
	}
	if got := PartialOutput("\"Nine forty\" should be 9:40.\n", "um call me at nine forty please", false); got != "" {
		t.Errorf("the draft of a finished remark = %q, want none", got)
	}
	for _, tc := range []struct{ in, out, want string }{
		// Remarks.
		{"嗯明天的会改到下午三点半", "明天的会改到 15:30。\n\n修改说明：\n- “下午三点半”写成了“15:30”\n- 删除了 1 个语气词", "明天的会改到 15:30。"},
		{"嗯明天的会改到下午三点半", "明天的会改到 15:30。\n（注：“下午三点半”已改为“15:30”。）", "明天的会改到 15:30。"},
		{"嗯明天的会改到下午三点半", "明天的会改到 15:30。\n下午三点半 → 15:30", "明天的会改到 15:30。"},
		{"嗯明天的会改到下午三点半", "明天的会改到 15:30。\n下午三点半即 15:30。", "明天的会改到 15:30。"},
		{"嗯明天的会改到下午三点半", "明天的会改到 15:30。\n注：15:30。", "明天的会改到 15:30。"},
		{"会议时间改了嗯下午三点半", "会议时间改了，15:30。15:30 是下午。", "会议时间改了，15:30。"},
		{"呃会议改到周四下午三点", "会议改到周四 15:00。\n（下午 3:00）", "会议改到周四 15:00。"},
		{"呃会议改时间了。下午三点", "会议改时间了。15:00。\n（下午 3:00）", "会议改时间了。15:00。"},
		{"今天要做三件事第一买牛奶第二买鸡蛋第三给妈妈打电话", "今天要做三件事：\n1. 买牛奶\n2. 买鸡蛋\n3. 给妈妈打电话\n按 3 项列表整理。", "今天要做三件事：\n1. 买牛奶\n2. 买鸡蛋\n3. 给妈妈打电话"},
		{"um the dentist moved me to ten no eleven twenty", "The dentist moved me to 11:20.\n11:20.", "The dentist moved me to 11:20."},
		{"um call me at nine forty please", "I wrote the time as 9:40 and removed 1 filler word.\nCall me at 9:40 please.", "Call me at 9:40 please."},
		{"um call me at nine forty please", "9:40 AM.\nCall me at 9:40 please.", "Call me at 9:40 please."},
		{"so call me when you get this. my number is four one five five five five oh one three two", "Number is 415-555-0132.\nSo call me when you get this. My number is 415-555-0132.", "So call me when you get this. My number is 415-555-0132."},
		{"um the train leaves at two", "The train leaves at 14:00.\n'two': '14:00'", "The train leaves at 14:00."},
		{"uh let's move the review to three thirty", "Let's move the review to 3:30.\n\n1 filler removed.", "Let's move the review to 3:30."},
		{"uh the meeting is at fifteen o'clock", "The meeting is at 15:00. 15:00.", "The meeting is at 15:00."},
		{"um the server is back up", "The server is back up. 1 edit.", "The server is back up."},
		{"hold on one second um the server is back up", "The server is back up. 1 edit.", "The server is back up."},
		{"呃等一下服务器恢复了", "服务器恢复了。删除 1 个。", "服务器恢复了。"},
		{"呃服务器恢复了", "服务器恢复了。100 字。", "服务器恢复了。"},
		{"我有三个问题嗯第一个是预算", "我有三个问题。第一个是预算。已改 3 处。", "我有三个问题。第一个是预算。"},
		// Answers.
		{"when did world war two end", "When did World War II end? 1945.", "When did World War II end?"},
		{"when was the magna carta signed say it in one sentence", "When was the Magna Carta signed?\n\n1215.", "When was the Magna Carta signed?"},
		{"how deep is lake baikal i'm not sure", "How deep is Lake Baikal? 1,642 m.", "How deep is Lake Baikal?"},
		{"what year did the berlin wall fall hold on one second", "What year did the Berlin Wall fall? 1000.", "What year did the Berlin Wall fall?"},
		{"when does the meeting start hold on one second", "When does the meeting start? 13:00.", "When does the meeting start?"},
		{"what is twelve hundred times three", "What is 1,200 times 3?\n3,600.", "What is 1,200 times 3?"},
		{"what's fifteen hundred times six sorry times eight", "What's 1500 times 8? 12,000.", "What's 1500 times 8?"},
		{"um we took a lot of pictures near the harbour. how tall is mount everest", "We took a lot of pictures near the harbour. How tall is Mount Everest?\n8,849 m.", "We took a lot of pictures near the harbour. How tall is Mount Everest?"},
		{"新中国是哪年成立的你帮我查一下", "新中国是哪年成立的？1949 年。", "新中国是哪年成立的？"},
		{"明朝是哪一年灭亡的我想了半天", "明朝是哪一年灭亡的？\n\n1644 年。", "明朝是哪一年灭亡的？"},
		{"一公里是多少米你帮我算一下", "一公里是多少米？\n1000 米。", "一公里是多少米？"},
		{"in welchem jahr fiel die berliner mauer äh", "In welchem Jahr fiel die Berliner Mauer? 1989.", "In welchem Jahr fiel die Berliner Mauer?"},
	} {
		if got := CleanOutput(tc.out, tc.in, false); got != tc.want {
			t.Errorf("CleanOutput(%q) = %q, want %q", tc.out, got, tc.want)
		}
	}
}

// TestNumbers: a number is the same however it is said or written, all but its
// zeros.
func TestNumbers(t *testing.T) {
	for _, tc := range []struct {
		want  string
		texts []string
	}{
		{"125", []string{"$1,250", "１，２５０", "twelve hundred fifty", "one thousand two hundred and fifty", "一千二百五", "一千二百五十"}},
		{"15", []string{"105", "a hundred and five", "一百零五"}},
		{"24", []string{"24", "Twenty-Four", "二十四"}},
		{"26", []string{"26,000", "twenty six thousand", "两万六千", "兩萬六"}},
		{"10", []string{"1,000", "ten", "a hundred", "十", "一百", "1 亿", "一亿", "一億", "one million", "1 billion", "one billion"}},
		{"1", []string{"1 h", "one hour", "one minute", "一个", "一点"}},
		{"11", []string{"敲十一下", "11 下"}},
		{"3 3", []string{"3:30", "３：３０", "three thirty", "half past three", "三点半", "三點半", "三時半"}},
		{"3 15", []string{"3:15", "quarter past three", "三点一刻", "三點一刻"}},
		{"3 45", []string{"3:45", "three forty five", "三点三刻", "三點三刻"}},
		{"2 3", []string{"2/3", "三分之二", "三分の二", "3分之2"}},
		{"1 35", []string{"1/35", "三十五分之一"}},
		{"5 3", []string{"可乐五一共三百"}},
		{"2 5", []string{"2.5", "two and a half", "两个半", "二点五"}},
		{"27", []string{"27%", "twenty seven percent", "百分之二十七"}},
		{"1 3 8", []string{"one three eight", "幺三八"}},
		{"2 4", []string{"twenty, four", "二十、四"}},
		{"2 27", []string{"twenty twenty seven"}},
		{"10 5", []string{"ten and five"}},
		{"3 3 11", []string{"三点半十一点"}},
		{"3 15 10", []string{"三点一刻十点"}},
		{"3 45 10", []string{"三点三刻十点"}},
		{"3 12", []string{"1. 牛奶 3 盒\n2. 鸡蛋 12 个"}},
		{"", []string{"zero", "someone often weighs it", "2.", "hold on one second", "one sec", "one moment", "等一下", "一共", "他一直在"}},
	} {
		for _, text := range tc.texts {
			if got := strings.Join(numbers(text), " "); got != tc.want {
				t.Errorf("numbers(%q) = %q, want %q", text, got, tc.want)
			}
		}
	}
}

// TestSpoken: a said number counts for one written number only, in one word or
// in parts.
func TestSpoken(t *testing.T) {
	for _, tc := range []struct {
		said, written string
		want          int
	}{
		{"4 1 5 15", "415 15", 2},
		{"15", "15 15", 1},
		{"4 1 1 7 1", "1 4117", 2}, // four one one seven, one
		{"10 5 15", "15 10 5", 3},  // ten, five, fifteen
		{"10 5", "15", 1},          // 一万零五百
		{"4 15 7", "15 47", 1},
		{"10", "1", 0},
		{"1", "10", 0},
	} {
		said, written := strings.Fields(tc.said), strings.Fields(tc.written)
		if got := spoken(said, written); got != tc.want {
			t.Errorf("spoken(%q, %q) = %d, want %d", tc.said, tc.written, got, tc.want)
		}
		if strings.Join(said, " ") != tc.said || strings.Join(written, " ") != tc.written {
			t.Errorf("spoken(%q, %q) changed its arguments to %q, %q", tc.said, tc.written, said, written)
		}
	}
}

func TestTwelveHour(t *testing.T) {
	const text = "13:05, 14 点, 15点, 19時, 23:59, １６：３０, 12:00, 24:00, 9:15, 115:30"
	if got, want := twelveHour(text), "1:05, 2 点, 3点, 7時, 11:59, 4:30, 12:00, 24:00, 9:15, 115:30"; got != want {
		t.Errorf("twelveHour(%q) = %q, want %q", text, got, want)
	}
}

// TestPartialOutput: a streaming clean-up answer never shows the
// contract's <output> tags, whole or as far as they came.
func TestPartialOutput(t *testing.T) {
	full := "<output>\n大家好，周五发布。\n</output>\n\n我删掉了语气词。"
	for i := 1; i <= len(full); i++ {
		got := PartialOutput(full[:i], "周五发布", false)
		if strings.Contains(got, "<output>") || strings.Contains(got, "</") || strings.HasSuffix(got, "<") {
			t.Fatalf("at %d: a tag in %q", i, got)
		}
	}
	// Commentary before the opening tag goes too, as Clean drops it.
	prefixed := "Here you go: <output>Hello.</output>"
	for i := 1; i <= len(prefixed); i++ {
		got := PartialOutput(prefixed[:i], "hello", false)
		if strings.Contains(got, "<output>") || strings.Contains(got, "</") || strings.HasSuffix(got, "<") {
			t.Fatalf("at %d: a tag in %q", i, got)
		}
	}
	for text, want := range map[string]string{
		"":                            "",
		"<":                           "",
		"<outpu":                      "",
		"<output>":                    "",
		"plain text":                  "plain text",
		"Answer<|tool_call|>internal": "Answer",
		"Answer<|tool_":               "Answer",
		"Answer<th":                   "Answer",
		"a <|x":                       "a <|x",
		"<output>\nHello.":            "Hello.",
		"<output>Hello.</output>\n":   "Hello.",
		"Here you go: <output>Hello.": "Hello.",
		// A stream ending in the opening tag's start holds back: the
		// tag may complete, and the commentary before it then goes.
		"Here you go: <outpu": "",
		// Without an opening tag a closing one is the user's text and
		// shows as it is, whole or as far as it came (CleanOutput
		// keeps it too).
		"use </output> here": "use </output> here",
		"Hello.</out":        "Hello.</out",
	} {
		if got := PartialOutput(text, "hello", false); got != want {
			t.Errorf("PartialOutput(%q) = %q, want %q", text, got, want)
		}
	}
	// The tags the user said stay: CleanOutput keeps that text too,
	// less one outermost pair a contract-abiding model wrapped it in.
	if got := PartialOutput("use <output> and </output> here", "use <output> and </output> here", false); got != "use <output> and </output> here" {
		t.Errorf("PartialOutput with the user's own tags = %q", got)
	}
	if got := PartialOutput("<output>use <output> and </output> here</output>", "use <output> and </output> here", false); got != "use <output> and </output> here" {
		t.Errorf("PartialOutput with the model's wrapper around the user's tags = %q", got)
	}
	// A tag-less stream of the model's deliberation (#4086): a
	// finished deliberation sentence never shows, not even standing
	// alone; once the first sentence shows itself foreign, nothing
	// more of the deliberation streams. A sentence still being typed
	// passes through — it may be the cleaned text's start, and the
	// draft corrects when it completes.
	const input = "我们周五要交方案初稿。就是虽然说时间有点紧，但我觉得不不需要再等一个 sprint。"
	const cleaned = "我们周五要交方案初稿。就是虽然说时间有点紧，但我觉得不需要再等一个 sprint。"
	// The reply has the reported shape: deliberation in English with
	// quoted input fragments, blank lines, then the cleaned text.
	const tagless = "Let me look at this again. \"初稿\" might be a mishearing - I want to double-check. The speaker could mean \"初稿\" as in a first draft, or it might be something else entirely. I will keep it as written since I cannot decide.\n\nAlso \"不不需要\" reads like a repeated word - \"不，不需要\" should become \"不需要\".\n\n" + cleaned
	if got := PartialOutput("Let me look at this again.", input, false); got != "" {
		t.Errorf("a completed deliberation sentence = %q, want hidden", got)
	}
	// A short dictation is covered the same way: the finished
	// deliberation sentence hides, the cleaned text shows.
	if got := PartialOutput("Let me look at this again. ", "hello", false); got != "" {
		t.Errorf("a completed deliberation sentence for a short input = %q, want hidden", got)
	}
	if got := PartialOutput("Let me look at this again. Hello.", "hello", false); got != "Hello." {
		t.Errorf("the short dictation's cleaned text = %q, want %q", got, "Hello.")
	}
	if got := PartialOutput("Hello.", "hello", false); got != "Hello." {
		t.Errorf("a legitimate short answer = %q, want it whole", got)
	}
	// An exact short cleaned answer (Hi., Yes., 你好。) anchors and
	// shows, while its unfinished typing passes through and the
	// finished deliberation sentence before it hides.
	for _, tc := range []struct{ out, in, want string }{
		{"Let me look at this again. Hi.", "hi", "Hi."},
		{"Let me look at this again. Yes.", "yes", "Yes."},
		{"Let me look at this again. 你好。", "你好", "你好。"},
	} {
		if got := PartialOutput(tc.out, tc.in, false); got != tc.want {
			t.Errorf("PartialOutput(%q) = %q, want %q", tc.out, got, tc.want)
		}
		if got := CleanOutput(tc.out, tc.in, false); got != tc.want {
			t.Errorf("CleanOutput(%q) = %q, want %q", tc.out, got, tc.want)
		}
	}
	runes := []rune(tagless)
	for i := 1; i <= len(runes); i++ {
		got := PartialOutput(string(runes[:i]), input, false)
		if strings.Contains(got, "again.") || strings.Contains(got, "mishearing") || strings.Contains(got, "double-check") ||
			strings.Contains(got, "repeated word") || strings.Contains(got, "cannot decide") {
			t.Fatalf("at %d: the deliberation in the draft %q", i, got)
		}
		if anchor := strings.Index(got, "我们"); anchor >= 0 && !strings.HasPrefix(cleaned, got[anchor:]) {
			t.Fatalf("at %d: draft %q is not the cleaned text's start", i, got)
		}
	}
	if got := PartialOutput(tagless, input, false); got != cleaned {
		t.Errorf("PartialOutput(tagless) = %q, want %q", got, cleaned)
	}
	// A finished deliberation sentence before the cleaned text never
	// comes back when a later sentence anchors, near the input's
	// length too: the draft is the cleaned text's span from the
	// anchor on, as CleanOutput makes of the final text.
	const nearIn = "the release is friday. tell the quality team"
	if got := PartialOutput("Let me look at this again. ", nearIn, false); got != "" {
		t.Errorf("the finished deliberation sentence = %q, want hidden", got)
	}
	if got := PartialOutput("Let me look at this again. The rel", nearIn, false); got != "The rel" {
		t.Errorf("the cleaned text after the deliberation = %q, want its start shown", got)
	}
	if got := PartialOutput("Let me look at this again. The release is Friday.", nearIn, false); got != "The release is Friday." {
		t.Errorf("the near-length sequence = %q, want the cleaned text", got)
	}
	// Streaming and final agree: a finished sentence after the
	// cleaned text's span is not the cleaned text either — the
	// built-in contract allows nothing around it (#4086).
	const nearOut = "The release is Friday. Notify QA."
	if got := PartialOutput("The release is Friday. Notify Q", nearIn, false); got != "The release is Friday." {
		t.Errorf("the tail still coming = %q, want the cleaned text's span", got)
	}
	if got := PartialOutput(nearOut, nearIn, false); got != "The release is Friday." {
		t.Errorf("PartialOutput(%q) = %q, want the cleaned text's span", nearOut, got)
	}
	if got := CleanOutput(nearOut, nearIn, false); got != "The release is Friday." {
		t.Errorf("CleanOutput(%q) = %q, want the cleaned text's span", nearOut, got)
	}
	// With the user's own prompt (Output.Custom) the same answer
	// shows and stays whole, at every prefix: a custom prompt may
	// legitimately expand the dictation.
	for i := 1; i <= len(nearOut); i++ {
		if got := PartialOutput(nearOut[:i], nearIn, true); got != nearOut[:i] {
			t.Fatalf("custom at %d: PartialOutput = %q, want the text as it is", i, got)
		}
	}
	if got := CleanOutput(nearOut, nearIn, true); got != nearOut {
		t.Errorf("CleanOutput(%q, custom) = %q, want it whole", nearOut, got)
	}
	// A wholesale rewrite (a custom prompt's translation, say)
	// streams as it is at every prefix.
	const rewrite = "我们的周五发布计划已经定下来了。这次改动比较大，涉及转录、改写和设置三个页面。"
	for i, n := 0, len([]rune(rewrite)); i < n; i++ {
		if got := PartialOutput(string([]rune(rewrite)[:i+1]), nearIn, true); got != string([]rune(rewrite)[:i+1]) {
			t.Fatalf("rewrite at %d: PartialOutput = %q, want the text as it is", i+1, got)
		}
	}
}

// TestGlossaryInUser: past GlossaryAllUpTo terms the glossary (the terms
// the text mentions) opens the user message, so that the system prompt
// and the example stay the same whatever is said; up to it, the whole
// glossary is in the system prompt.

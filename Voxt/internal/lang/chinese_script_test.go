package lang

import "testing"

// TestChineseScript: the script dictation is written in, by the main
// language and the languages the user reads.
func TestChineseScript(t *testing.T) {
	for _, c := range []struct {
		main  string
		reads []string
		want  string
	}{
		{"zh", []string{"zh-Hans-US", "en-US"}, "zh-Hans"},
		{"zh", []string{"en-US", "zh-Hant-TW"}, "zh-Hant"},
		{"zh", []string{"zh-TW"}, "zh-Hant"},
		{"zh", []string{"zh-HK"}, "zh-Hant"},
		{"zh", []string{"zh-CN"}, "zh-Hans"},
		{"zh", []string{"en-US", "zh-Hans"}, "zh-Hans"}, // the app's language last
		{"zh", []string{"en-US", "en"}, ""},             // nothing says: the model's
		{"zh", nil, ""},
		{"zh-Hant", []string{"zh-Hans-CN"}, "zh-Hant"}, // the main language's own
		{"zh-Hans", []string{"zh-Hant-TW"}, "zh-Hans"},
		{"yue", []string{"zh-Hant-HK"}, "zh-Hant"}, // Hong Kong Cantonese
		{"yue", []string{"zh-Hans-CN"}, "zh-Hans"}, // Guangzhou Cantonese
		{"yue", []string{"yue"}, "zh-Hant"},
		{"yue", []string{"en-US"}, ""},
		{"en", []string{"zh-Hans-CN"}, ""},
		{"ja", []string{"zh-Hant-TW"}, ""},
		{"", []string{"zh-Hans-CN"}, ""},
	} {
		if got := ChineseScript(c.main, c.reads); got != c.want {
			t.Errorf("ChineseScript(%q, %q) = %q, want %q", c.main, c.reads, got, c.want)
		}
	}
}

// TestChineseScriptMixed: Whisper's mixed sentence comes out in one
// script, English words untouched.
func TestChineseScriptMixed(t *testing.T) {
	const mixed = "這個Pool Request我已经Rebase到Main了，測過了就可以Merge。"
	if got, want := RenderChineseScript(mixed, ChineseScript("zh", []string{"zh-Hans-US"})), "这个Pool Request我已经Rebase到Main了，测过了就可以Merge。"; got != want {
		t.Errorf("Simplified: %q, want %q", got, want)
	}
	if got, want := RenderChineseScript(mixed, ChineseScript("zh", []string{"zh-Hant-TW"})), "這個Pool Request我已經Rebase到Main了，測過了就可以Merge。"; got != want {
		t.Errorf("Traditional: %q, want %q", got, want)
	}
	if got := RenderChineseScript(mixed, ChineseScript("zh", []string{"en-US"})); got != mixed {
		t.Errorf("no Chinese read: %q, want it unchanged", got)
	}
}

// TestTraditionalStays: text already in Traditional is not converted again,
// so a cleaned answer or zh-TW speech keeps its characters.
func TestTraditionalStays(t *testing.T) {
	for _, text := range []string{"不要干擾群組", "皇后說台灣的天氣", "台積電，不要干擾我們", "以後裡面再說。"} {
		if got := RenderChineseScript(text, "zh-Hant"); got != text {
			t.Errorf("%q became %q", text, got)
		}
	}
	for _, text := range []string{"不要干扰我，以后再说。", "头发", "请发邮件给我", "以后"} {
		once := RenderChineseScript(text, "zh-Hant")
		if twice := RenderChineseScript(once, "zh-Hant"); once == text || twice != once {
			t.Errorf("%q: once %q, twice %q", text, once, twice)
		}
	}
	// Words left in Simplified are converted, and the others stay, with or
	// without punctuation between them.
	for _, c := range []struct{ text, want string }{
		{"不要干擾我們，请发邮件", "不要干擾我們，請發郵件"},
		{"不要干擾我們请发邮件", "不要干擾我們請發郵件"},
		{"请不要干擾皇后以後再说", "請不要干擾皇后以後再說"},
	} {
		if got := RenderChineseScript(c.text, "zh-Hant"); got != c.want {
			t.Errorf("%q: got %q, want %q", c.text, got, c.want)
		}
	}
}

// TestTaiwanForms: converted text has the characters Taiwan writes.
func TestTaiwanForms(t *testing.T) {
	const want = "台灣的群眾為了吃麵，看著床在家裡才啟動。"
	once := RenderChineseScript("台湾的群众为了吃面，看着床在家里才启动。", "zh-Hant")
	if twice := RenderChineseScript(once, "zh-Hant"); once != want || twice != want {
		t.Errorf("once %q, twice %q, want %q", once, twice, want)
	}
}

func TestWithChineseScript(t *testing.T) {
	for _, c := range []struct{ main, script, want string }{
		{"zh", "zh-Hant", "zh-Hant"}, {"zh-Hans", "zh-Hant", "zh-Hant"}, {"yue", "zh-Hans", "yue-Hans"},
		{"zh-TW", "zh-Hant", "zh-Hant"}, {"zh", "", "zh"}, {"en", "zh-Hant", "en"},
	} {
		if got := WithChineseScript(c.main, c.script); got != c.want {
			t.Errorf("WithChineseScript(%q, %q) = %q, want %q", c.main, c.script, got, c.want)
		}
	}
}

func TestChineseWriter(t *testing.T) {
	for _, c := range []struct {
		name, script, text, said, want string
		terms                          []string
	}{
		{"Traditional", "zh-Hant", "请发邮件给我", "zh", "請發郵件給我", nil},
		{"Simplified", "zh-Hans", "請發郵件給我", "", "请发邮件给我", nil},
		{"no script", "", "請发邮件", "zh", "請发邮件", nil},
		{"Japanese by name", "zh-Hans", "東京駅", "ja", "東京駅", nil},
		{"Japanese by its English name", "zh-Hans", "日本語", "Japanese", "日本語", nil},
		{"Japanese by its characters", "zh-Hant", "国会前駅", "", "国会前駅", nil},
		{"Chinese naming a Japanese place", "zh-Hant", "我们去金沢", "", "我們去金沢", nil},
		{"Chinese by its English name", "zh-Hans", "日本語", "Chinese", "日本语", nil},
		{"Japanese by its kana", "zh-Hans", "東京駅で会いましょう", "", "東京駅で会いましょう", nil},
		{"a term in the script keeps its spelling", "zh-Hant", "请问台积电", "", "請問台積電", []string{"台積電"}},
		{"a term in the other script does not", "zh-Hant", "学习机器学习", "", "學習機器學習", []string{"机器学习"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			if got := NewChineseWriter(c.script, c.terms...).Write(c.text, c.said); got != c.want {
				t.Errorf("got %q, want %q", got, c.want)
			}
		})
	}
}

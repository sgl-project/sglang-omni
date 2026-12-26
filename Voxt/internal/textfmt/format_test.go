package textfmt

import "testing"

func TestParseChineseSpacing(t *testing.T) {
	cases := []struct {
		in   string
		want ChineseSpacingMode
	}{
		{"", ChineseSpacingOff},
		{"off", ChineseSpacingOff},
		{"OFF", ChineseSpacingOff},
		{"latin", ChineseSpacingLatin},
		{"  Latin  ", ChineseSpacingLatin},
		{"latin_and_digits", ChineseSpacingLatinAndDigits},
		{"LATIN_AND_DIGITS", ChineseSpacingLatinAndDigits},
		{"unknown", ChineseSpacingOff},
	}
	for _, tc := range cases {
		if got := ParseChineseSpacing(tc.in); got != tc.want {
			t.Errorf("ParseChineseSpacing(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestZeroValueOptionsNoOp(t *testing.T) {
	inputs := []string{
		"今天是12月18日，想出来hang out的。",
		"Hello world.",
		"¿Cómo estás?",
		"再想想...。",
	}
	for _, in := range inputs {
		if got := Format(in, Options{}); got != in {
			t.Errorf("Format(%q, Options{}) = %q, want unchanged", in, got)
		}
	}
}

func TestOmitTrailingPeriodMultilingualAndGuards(t *testing.T) {
	cases := []struct {
		name string
		in   string
		want string
	}{
		// Basic declarative periods across scripts
		{"zh-period", "今天天气不错。", "今天天气不错"},
		{"zh-period-trailing-spaces", "今天天气不错。  \t", "今天天气不错"},
		{"en-period", "Let's meet tomorrow.", "Let's meet tomorrow"},
		{"es-period", "Nos vemos mañana.", "Nos vemos mañana"},
		{"fr-period", "À demain.", "À demain"},
		{"de-period", "Bis morgen.", "Bis morgen"},
		{"ru-period", "До завтра.", "До завтра"},
		{"hi-danda", "मैं कल आऊँगा।", "मैं कल आऊँगा"},
		{"hi-double-danda", "धन्यवाद॥", "धन्यवाद"},
		{"ar-urdu-fullstop", "شکریہ۔", "شکریہ"},
		{"ar-ascii-period", "أراك غدا.", "أراك غدا"},
		{"ko-period", "내일 봐요.", "내일 봐요"},
		{"ja-period", "また明日ね。", "また明日ね"},
		{"armenian-verjaket", "Շնորհակալություն։", "Շնորհակալություն"},
		{"ethiopic-fullstop", "ሰላም።", "ሰላም"},

		// Question and exclamation marks preserved across scripts (incl. Spanish inverted)
		{"zh-question", "你觉得合理吗？", "你觉得合理吗？"},
		{"zh-excl", "太好了！", "太好了！"},
		{"en-question", "Does this work?", "Does this work?"},
		{"en-excl", "Great job!", "Great job!"},
		{"es-question", "¿Cómo estás?", "¿Cómo estás?"},
		{"es-excl", "¡Qué bien!", "¡Qué bien!"},
		{"ar-question", "كيف حالك؟", "كيف حالك؟"},
		{"interrobang", "Really‽", "Really‽"},
		{"double-excl-q", "What⁉", "What⁉"},
		{"q-excl", "Seriously⁈", "Seriously⁈"},
		{"lone-es-open-q", "¿", "¿"},
		{"lone-es-open-excl", "¡", "¡"},

		// Multi-paragraph: only the very final declarative period is stripped
		{"multi-paragraph", "第一段结束。\n\n第二段结束。", "第一段结束。\n\n第二段结束"},
		{"multi-paragraph-en", "First sentence.\nSecond sentence.", "First sentence.\nSecond sentence"},
		{"multi-paragraph-ends-question", "第一段结束。\n\n可以吗？", "第一段结束。\n\n可以吗？"},

		// Ellipses and consecutive periods preserved
		{"ascii-double-dot", "Wait..", "Wait.."},
		{"ascii-ellipsis", "Wait...", "Wait..."},
		{"cjk-ellipsis", "无语……", "无语……"},
		{"cjk-double-period", "嗯。。", "嗯。。"},
		{"hi-double-danda-repeat", "हाँ।।", "हाँ।।"},
		{"urdu-double-stop", "ہاں۔۔", "ہاں۔۔"},
		{"unicode-ellipsis", "Hmm…", "Hmm…"},

		// Single stray 。 after ellipsis stripped
		{"stray-period-after-ascii-ellipsis", "再想想...。", "再想想..."},
		{"stray-period-after-cjk-ellipsis", "无语……。", "无语……"},

		// Single punctuation alone preserved
		{"single-ascii-dot", ".", "."},
		{"single-cjk-dot", "。", "。"},

		// Abbreviations preserved
		{"abbrev-us", "He moved to the U.S.", "He moved to the U.S."},
		{"abbrev-eg", "Use a fruit, e.g.", "Use a fruit, e.g."},
		{"abbrev-ie", "The first one, i.e.", "The first one, i.e."},
		{"abbrev-am", "Meet at 9 a.m.", "Meet at 9 a.m."},

		// Protected trailing spans preserved
		{"trailing-url", "https://github.com/sgl-project/sglang-omni/pull/5388", "https://github.com/sgl-project/sglang-omni/pull/5388"},
		{"trailing-email", "me@example.com", "me@example.com"},
		{"trailing-path", "Voxt/ios/App/project.yml", "Voxt/ios/App/project.yml"},
		{"trailing-inline-code", "`foo.bar()`", "`foo.bar()`"},
		{"trailing-fenced-code", "```go\nfmt.Println()\n```", "```go\nfmt.Println()\n```"},
		{"trailing-md-link", "[Voxt](https://example.com/a.b)", "[Voxt](https://example.com/a.b)"},
		{"trailing-latex", `\(a + b = c.\)`, `\(a + b = c.\)`},
		{"trailing-period-after-url", "请看https://example.com。", "请看https://example.com"},
		{"trailing-period-after-code", "运行`make test`。", "运行`make test`"},

		// Non-terminal punctuation untouched
		{"comma", "你好，", "你好，"},
		{"semicolon", "你好；", "你好；"},
		{"no-punct", "今天是12月18日", "今天是12月18日"},
	}

	opts := Options{OmitTrailingPeriod: true, ChineseSpacing: ChineseSpacingOff}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := Format(tc.in, opts); got != tc.want {
				t.Errorf("Format(%q) = %q, want %q", tc.in, got, tc.want)
			}
		})
	}
}

func TestChineseSpacingModesAndProtections(t *testing.T) {
	cases := []struct {
		name           string
		in             string
		omitPeriod     bool
		wantOff        string
		wantLatin      string
		wantLatinDigit string
	}{
		{
			name:           "vinen-exact",
			in:             "今天是12月18日，想出来hang out的。",
			omitPeriod:     true,
			wantOff:        "今天是12月18日，想出来hang out的",
			wantLatin:      "今天是12月18日，想出来 hang out 的",
			wantLatinDigit: "今天是 12 月 18 日，想出来 hang out 的",
		},
		{
			name:           "date-time-room",
			in:             "明天下午3点半在B2层meeting room见。",
			omitPeriod:     true,
			wantOff:        "明天下午3点半在B2层meeting room见",
			wantLatin:      "明天下午3点半在 B2层 meeting room 见",
			wantLatinDigit: "明天下午 3 点半在 B2 层 meeting room 见",
		},
		{
			name:           "mixed-tech",
			in:             "我刚把PR提交到GitHub上了，大概改了200行代码。",
			omitPeriod:     true,
			wantOff:        "我刚把PR提交到GitHub上了，大概改了200行代码",
			wantLatin:      "我刚把 PR 提交到 GitHub 上了，大概改了200行代码",
			wantLatinDigit: "我刚把 PR 提交到 GitHub 上了，大概改了 200 行代码",
		},
		{
			name:           "version",
			in:             "升级到v2.1.3版本之后修复了bug",
			wantOff:        "升级到v2.1.3版本之后修复了bug",
			wantLatin:      "升级到 v2.1.3版本之后修复了 bug",
			wantLatinDigit: "升级到 v2.1.3 版本之后修复了 bug",
		},
		{
			name:           "time-and-q3",
			in:             "我们14:30开会讨论Q3计划",
			wantOff:        "我们14:30开会讨论Q3计划",
			wantLatin:      "我们14:30开会讨论 Q3计划",
			wantLatinDigit: "我们 14:30 开会讨论 Q3 计划",
		},
		{
			name:           "percent",
			in:             "准确率从70%提升到了95.5%",
			wantOff:        "准确率从70%提升到了95.5%",
			wantLatin:      "准确率从70%提升到了95.5%",
			wantLatinDigit: "准确率从 70% 提升到了 95.5%",
		},
		{
			name:           "iso-date",
			in:             "截止日期是2026-12-19别忘了",
			wantOff:        "截止日期是2026-12-19别忘了",
			wantLatin:      "截止日期是2026-12-19别忘了",
			wantLatinDigit: "截止日期是 2026-12-19 别忘了",
		},
		{
			name:           "currency",
			in:             "大概花了$100或者¥500吧",
			wantOff:        "大概花了$100或者¥500吧",
			wantLatin:      "大概花了$100或者¥500吧",
			wantLatinDigit: "大概花了 $100 或者 ¥500 吧",
		},
		{
			name:           "currency-no-digit",
			in:             "用$符号表示美元",
			wantOff:        "用$符号表示美元",
			wantLatin:      "用$符号表示美元",
			wantLatinDigit: "用$符号表示美元",
		},
		{
			name:           "storage-unit",
			in:             "这个模型占8GB内存",
			wantOff:        "这个模型占8GB内存",
			wantLatin:      "这个模型占8GB 内存",
			wantLatinDigit: "这个模型占 8GB 内存",
		},
		{
			name:           "markdown-bold-italic",
			in:             "这是**重点**和*斜体*内容",
			wantOff:        "这是**重点**和*斜体*内容",
			wantLatin:      "这是**重点**和*斜体*内容",
			wantLatinDigit: "这是**重点**和*斜体*内容",
		},
		{
			name:           "protected-url",
			in:             "请看https://github.com/sgl-project/sglang-omni/pull/5388谢谢",
			wantOff:        "请看https://github.com/sgl-project/sglang-omni/pull/5388谢谢",
			wantLatin:      "请看 https://github.com/sgl-project/sglang-omni/pull/5388 谢谢",
			wantLatinDigit: "请看 https://github.com/sgl-project/sglang-omni/pull/5388 谢谢",
		},
		{
			name:           "protected-email",
			in:             "发给me@example.com即可",
			wantOff:        "发给me@example.com即可",
			wantLatin:      "发给 me@example.com 即可",
			wantLatinDigit: "发给 me@example.com 即可",
		},
		{
			name:           "protected-filepath",
			in:             "配置文件在Voxt/ios/App/project.yml里",
			wantOff:        "配置文件在Voxt/ios/App/project.yml里",
			wantLatin:      "配置文件在 Voxt/ios/App/project.yml 里",
			wantLatinDigit: "配置文件在 Voxt/ios/App/project.yml 里",
		},
		{
			name:           "protected-inline-code",
			in:             "运行`go test ./internal/textfmt`看看",
			wantOff:        "运行`go test ./internal/textfmt`看看",
			wantLatin:      "运行`go test ./internal/textfmt`看看",
			wantLatinDigit: "运行`go test ./internal/textfmt`看看",
		},
		{
			name:           "protected-fenced-code",
			in:             "示例\n```go\nvar x=1 //中文123\n```\n结束",
			wantOff:        "示例\n```go\nvar x=1 //中文123\n```\n结束",
			wantLatin:      "示例\n```go\nvar x=1 //中文123\n```\n结束",
			wantLatinDigit: "示例\n```go\nvar x=1 //中文123\n```\n结束",
		},
		{
			name:           "protected-markdown-link",
			in:             "查看[文档](https://example.com/a1b2)即可",
			wantOff:        "查看[文档](https://example.com/a1b2)即可",
			wantLatin:      "查看[文档](https://example.com/a1b2)即可",
			wantLatinDigit: "查看[文档](https://example.com/a1b2)即可",
		},
		{
			name:           "protected-latex",
			in:             `公式\(x+1=2\)在这里`,
			wantOff:        `公式\(x+1=2\)在这里`,
			wantLatin:      `公式\(x+1=2\)在这里`,
			wantLatinDigit: `公式\(x+1=2\)在这里`,
		},
		{
			name:           "already-spaced-no-double",
			in:             "今天是 12 月 18 日，想出来 hang out 的",
			wantOff:        "今天是 12 月 18 日，想出来 hang out 的",
			wantLatin:      "今天是 12 月 18 日，想出来 hang out 的",
			wantLatinDigit: "今天是 12 月 18 日，想出来 hang out 的",
		},
		{
			name:           "percentage-without-digit-no-space",
			in:             "符号%的意思",
			wantOff:        "符号%的意思",
			wantLatin:      "符号%的意思",
			wantLatinDigit: "符号%的意思",
		},
		{
			name:           "non-han-korean-untouched",
			in:             "오늘 12월 18일 API를 GitHub에서 확인했어요.",
			wantOff:        "오늘 12월 18일 API를 GitHub에서 확인했어요.",
			wantLatin:      "오늘 12월 18일 API를 GitHub에서 확인했어요.",
			wantLatinDigit: "오늘 12월 18일 API를 GitHub에서 확인했어요.",
		},
		{
			name:           "non-han-japanese-kana-guard",
			in:             "今日12月18日にGitHubでAPIを確認しました。",
			wantOff:        "今日12月18日にGitHubでAPIを確認しました。",
			wantLatin:      "今日12月18日にGitHubでAPIを確認しました。",
			wantLatinDigit: "今日12月18日にGitHubでAPIを確認しました。",
		},
		{
			name:           "non-han-japanese-katakana-guard",
			in:             "東京APIテスト123",
			wantOff:        "東京APIテスト123",
			wantLatin:      "東京APIテスト123",
			wantLatinDigit: "東京APIテスト123",
		},
		{
			name:           "non-han-spanish-untouched",
			in:             "¿Tienes la API v2 para el 18 de diciembre?",
			wantOff:        "¿Tienes la API v2 para el 18 de diciembre?",
			wantLatin:      "¿Tienes la API v2 para el 18 de diciembre?",
			wantLatinDigit: "¿Tienes la API v2 para el 18 de diciembre?",
		},
		{
			name:           "non-han-hindi-untouched",
			in:             "आज 18 दिसंबर को API अपडेट हुआ।",
			wantOff:        "आज 18 दिसंबर को API अपडेट हुआ।",
			wantLatin:      "आज 18 दिसंबर को API अपडेट हुआ।",
			wantLatinDigit: "आज 18 दिसंबर को API अपडेट हुआ।",
		},
		{
			name:           "non-han-arabic-untouched",
			in:             "تم تحديث API في 18 ديسمبر.",
			wantOff:        "تم تحديث API في 18 ديسمبر.",
			wantLatin:      "تم تحديث API في 18 ديسمبر.",
			wantLatinDigit: "تم تحديث API في 18 ديسمبر.",
		},
		{
			name:           "non-han-french-untouched",
			in:             "La version 2.1.3 est prête.",
			wantOff:        "La version 2.1.3 est prête.",
			wantLatin:      "La version 2.1.3 est prête.",
			wantLatinDigit: "La version 2.1.3 est prête.",
		},
		{
			name:           "non-han-german-untouched",
			in:             "Version 2.1.3 ist fertig.",
			wantOff:        "Version 2.1.3 ist fertig.",
			wantLatin:      "Version 2.1.3 ist fertig.",
			wantLatinDigit: "Version 2.1.3 ist fertig.",
		},
		{
			name:           "non-han-russian-untouched",
			in:             "Версия 2.1.3 готова.",
			wantOff:        "Версия 2.1.3 готова.",
			wantLatin:      "Версия 2.1.3 готова.",
			wantLatinDigit: "Версия 2.1.3 готова.",
		},
		{
			name:           "non-han-english-untouched",
			in:             "Ship v2.1.3 on 2026-12-19 at 14:30!",
			wantOff:        "Ship v2.1.3 on 2026-12-19 at 14:30!",
			wantLatin:      "Ship v2.1.3 on 2026-12-19 at 14:30!",
			wantLatinDigit: "Ship v2.1.3 on 2026-12-19 at 14:30!",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			modes := []struct {
				mode ChineseSpacingMode
				want string
			}{
				{ChineseSpacingOff, tc.wantOff},
				{ChineseSpacingLatin, tc.wantLatin},
				{ChineseSpacingLatinAndDigits, tc.wantLatinDigit},
			}
			for _, m := range modes {
				opts := Options{OmitTrailingPeriod: tc.omitPeriod, ChineseSpacing: m.mode}
				got := Format(tc.in, opts)
				if got != m.want {
					t.Errorf("mode=%s Format(%q) = %q, want %q", m.mode, tc.in, got, m.want)
				}
				// Idempotence check
				if again := Format(got, opts); again != got {
					t.Errorf("mode=%s not idempotent: Format(%q) = %q", m.mode, got, again)
				}
			}
		})
	}
}

package textfmt

import (
	"strings"
	"testing"
)

func BenchmarkFormat(b *testing.B) {
	shortText := "明天是5月20日，顺便测试dark mode。"
	mixedText := "版本2.2.0在https://example.com/search?q=1&p=2下载，联系user@example.com，占比50%左右，花了$100元，用C++写代码。"
	longText := strings.Repeat("把 README.md 和 demo 打包成 zip，在 macOS 上用 Voxt 听写第 42 行代码。", 20)

	inputs := []struct {
		name string
		text string
	}{
		{"short", shortText},
		{"mixed", mixedText},
		{"long", longText},
	}
	modes := []struct {
		name string
		opt  Options
	}{
		{"keep_off", Options{Punctuation: PunctuationKeep, Spacing: SpacingOff}},
		{"noEnd_off", Options{Punctuation: PunctuationNoEnd, Spacing: SpacingOff}},
		{"noEnd_add", Options{Punctuation: PunctuationNoEnd, Spacing: SpacingAdd}},
		{"noEnd_remove", Options{Punctuation: PunctuationNoEnd, Spacing: SpacingRemove}},
	}

	for _, in := range inputs {
		for _, m := range modes {
			b.Run(in.name+"/"+m.name, func(b *testing.B) {
				b.ReportAllocs()
				var out string
				for i := 0; i < b.N; i++ {
					out = Format(in.text, m.opt)
				}
				_ = out
			})
		}
	}
}

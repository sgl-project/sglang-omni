package textfmt

import "testing"

func TestFormatEdgeCases(t *testing.T) {
	tests := []struct {
		name string
		in   string
		opt  Options
		want string
	}{
		{
			name: "zero options is noop",
			in:   "明天是5月20日，顺便测试dark mode。",
			opt:  Options{},
			want: "明天是5月20日，顺便测试dark mode。",
		},
		{
			name: "off spacing leaves existing spaces and nbsp unchanged",
			in:   "看下  UI草图，还有\u00A0v2 的版本。",
			opt:  Options{Punctuation: PunctuationKeep, Spacing: SpacingOff},
			want: "看下  UI草图，还有\u00A0v2 的版本。",
		},
		{
			name: "off spacing with noEnd strips trailing punctuation only",
			in:   "我试了 VoxtNew，还有v2版本。",
			opt:  Options{Punctuation: PunctuationNoEnd, Spacing: SpacingOff},
			want: "我试了 VoxtNew，还有v2版本",
		},
		{
			name: "keep mode preserves short line punctuation",
			in:   "好的。\n谢谢！",
			opt:  Options{Punctuation: PunctuationKeep, Spacing: SpacingRemove},
			want: "好的。\n谢谢！",
		},
		{
			name: "noEnd preserves colon and digit units",
			in:   "标题：\n时间 12:\n占比 50%\n室温 20℃",
			opt:  Options{Punctuation: PunctuationNoEnd},
			want: "标题：\n时间 12:\n占比 50%\n室温 20℃",
		},
		{
			name: "noEnd strips em dash and trailing punctuation runs",
			in:   "等等——\n真的吗？！\n好的。。",
			opt:  Options{Punctuation: PunctuationNoEnd},
			want: "等等\n真的吗\n好的",
		},
		{
			name: "noEnd keeps book title marks and paired parens",
			in:   "推荐《三体》\n在(macOS)上",
			opt:  Options{Punctuation: PunctuationNoEnd},
			want: "推荐《三体》\n在(macOS)上",
		},
		{
			name: "remove handles attached prefix and suffix symbols",
			in:   "在 (macOS) 上用 `Voxt` 听写，花了 $100 元，用 C++ 写代码。",
			opt:  Options{Spacing: SpacingRemove},
			want: "在(macOS)上用`Voxt`听写，花了$100元，用C++写代码。",
		},
		{
			name: "remove leaves english word spaces and newlines untouched",
			in:   "第一行 dark mode\n第二行 LLM prompt 规则",
			opt:  Options{Spacing: SpacingRemove},
			want: "第一行dark mode\n第二行LLM prompt规则",
		},
		{
			name: "add then remove round-trips boundary spaces",
			in:   "明天是5月20日，顺便测试dark mode，用C++写50%代码。",
			opt:  Options{Spacing: SpacingAdd},
			want: "明天是 5 月 20 日，顺便测试 dark mode，用 C++ 写 50% 代码。",
		},
		{
			name: "empty string safe",
			in:   "",
			opt:  Options{Punctuation: PunctuationNoEnd, Spacing: SpacingAdd},
			want: "",
		},
		{
			name: "unicode line separator preserved",
			in:   "第一句。\u2028第二句。",
			opt:  Options{Punctuation: PunctuationNoEnd},
			want: "第一句\u2028第二句",
		},
		{
			name: "nbsp between cjk and latin removed",
			in:   "测试\u00A0Voxt\u00A0效果。",
			opt:  Options{Spacing: SpacingRemove, Punctuation: PunctuationNoEnd},
			want: "测试Voxt效果",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := Format(tc.in, tc.opt)
			if got != tc.want {
				t.Fatalf("Format(%q) = %q, want %q", tc.in, got, tc.want)
			}
			if again := Format(got, tc.opt); again != got {
				t.Fatalf("not idempotent: %q -> %q", got, again)
			}
		})
	}
}

func TestSpacingAddRemoveRoundTrip(t *testing.T) {
	src := "明天是5月20日，顺便测试dark mode，花了$100元，用C++写50%代码。"
	added := Format(src, Options{Spacing: SpacingAdd})
	removed := Format(added, Options{Spacing: SpacingRemove})
	if removed != src {
		t.Fatalf("round-trip mismatch:\n  src:     %q\n  added:   %q\n  removed: %q", src, added, removed)
	}
}

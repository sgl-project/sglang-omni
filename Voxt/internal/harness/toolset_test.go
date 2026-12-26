package harness

import "testing"

func TestTaskToolset(t *testing.T) {
	for _, tt := range []struct {
		words    string
		computer bool
		want     string
	}{
		{"帮我看看Gmail里有多少封未读邮件", true, "normal"},
		{"用 Safari 看看 Gmail 里有多少封未读邮件", true, "safari"},
		{"请用 Firefox 打开 Outlook 收件箱", true, "firefox"},
		{"Please use Safari to check Gmail", true, "safari"},
		{"用 Chrome 打开我的订单", true, "browser"},
		{"Open my orders in Chrome", true, "browser"},
		{"Check Gmail in Safari", true, "safari"},
		{"Read Outlook using Firefox.", true, "firefox"},
		{"Open https://example.org/Safari", true, "browser"},
		{"In Firefox, read Outlook", true, "firefox"},
		{"Check Gmail for messages about Safari", true, "normal"},
		{"查看 Gmail API 的实现，用 grep 找出所有调用点", true, "normal"},
		{"Check Gmail API tests", true, "normal"},
		{"Use Safari to check Gmail", false, "normal"},
		{"Check my Outlook inbox", true, "browser"},
		{"Open https://example.org/ and summarize", true, "browser"},
		{"帮我打开 https://example.org/", true, "browser"},
		{"Check Gmail", false, "normal"},
		{"Save Gmail attachments to a file", true, "normal"},
		{"读取inbox.txt，告诉我未读数", false, "normal"},
		{"Read data.csv and calculate the median", true, "normal"},
		{"读取 a.md 并把结论追加到 b.md", true, "normal"},
		{"用 Safari 查 Gmail 并把结果保存为 report.md", true, "safari"},
		{"Translate “check Gmail” into French", true, "normal"},
		{"在仓库中查找 Gmail 收件箱的实现", true, "normal"},
		{"Explain how my Chrome extensions work", true, "normal"},
		{"Read data.csv and write a summary to report.md", true, "normal"},
		{"Read https://example.org/a.txt", true, "normal"},
		{"Explain the Gmail API", true, "normal"},
		{"Inspect project dependencies", true, "normal"},
	} {
		if got := taskToolset(tt.words, tt.computer); got != tt.want {
			t.Errorf("%q: got %q want %q", tt.words, got, tt.want)
		}
	}
}

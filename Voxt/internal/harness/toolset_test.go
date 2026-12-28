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
		{"Check Gmail in my Chrome", true, "browser"},
		{"Open Outlook using signed-in Chrome.", true, "browser"},
		{"Translate 'Check Gmail in my Chrome' into Chinese", true, "normal"},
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
		{"在 Chrome.md 中查找所有 TODO", true, "normal"},
		{"Use Safari.py to generate a report", true, "normal"},
		{"Read my Chrome.txt notes", true, "normal"},
		{"请用Firefox查看我的邮箱", true, "firefox"},
		{"Use Safari. Check the inbox", true, "safari"},
		{"Inspect project dependencies", true, "normal"},
	} {
		if got := taskToolset(tt.words, tt.computer); got != tt.want {
			t.Errorf("%q: got %q want %q", tt.words, got, tt.want)
		}
	}
}

func TestPersonalBrowserPreflight(t *testing.T) {
	for _, words := range []string{"Check Gmail in my Chrome", "Open Outlook using signed-in Chrome.", "请用我的 Chrome 打开 Gmail"} {
		if got := BrowserProblem(words, true, false); got != "isolated" {
			t.Errorf("%q: got %q want isolated", words, got)
		}
	}
}

func TestBrowserExtensionIsNotABrowserRequest(t *testing.T) {
	for words, want := range map[string]string{
		"在 Chrome 扩展里加一个“清空”按钮，然后运行测试":                                  "normal",
		"In the Chrome extension, add a clear button and run the tests": "normal",
		"在 Chrome 里打开 https://example.org":                              "browser",
		"用 Chrome 打开 https://example.org":                               "browser",
	} {
		if got := taskToolset(words, true); got != want {
			t.Errorf("%s: %s", words, got)
		}
	}
}

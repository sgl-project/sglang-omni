package harness

import "testing"

func TestTaskToolset(t *testing.T) {
	for _, tt := range []struct {
		words    string
		computer bool
		want     string
	}{
		{"帮我看看Gmail里有多少封未读邮件", true, "browser"},
		{"Check my Outlook inbox", true, "browser"},
		{"Open https://example.org/ and summarize", true, "browser"},
		{"帮我打开 https://example.org/", true, "browser"},
		{"Check Gmail", false, "normal"},
		{"Save Gmail attachments to a file", true, "normal"},
		{"读取inbox.txt，告诉我未读数", false, "read"},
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

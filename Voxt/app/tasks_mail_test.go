package main

import "testing"

func TestTaskMailDraft(t *testing.T) {
	for _, tt := range []struct {
		raw  string
		want taskMailDraft
	}{
		{"收件人：王老师\n抄送：李老师\n密送：王同学\n主题：明天 12:30\n正文：\n您好！\n\n下午见。", taskMailDraft{To: "王老师", CC: "李老师", BCC: "王同学", Subject: "明天 12:30", Body: "您好！\n\n下午见。"}},
		{"To: A <a@example.org>, B <b@example.org>\r\nCc: c@example.org\r\nbCC: d@example.org\r\nSubject: Review: report\r\n\r\nHi!\r\n\r\n  1. Read https://example.org/report", taskMailDraft{To: "A <a@example.org>, B <b@example.org>", CC: "c@example.org", BCC: "d@example.org", Subject: "Review: report", Body: "Hi!\n\n  1. Read https://example.org/report"}},
		{"**To:** Anna\n**Subject**: Call\n\nBody: Hello\nSubject: our call", taskMailDraft{To: "Anna", Subject: "Call", Body: "Hello\nSubject: our call"}},
		{"To: A\nSubject: B\n\n  First\n  Second", taskMailDraft{To: "A", Subject: "B", Body: "  First\n  Second"}},
		{"To: A\nSubject: B\nBody:\n\tFirst", taskMailDraft{To: "A", Subject: "B", Body: "\tFirst"}},
		{"收件人：甲\n主题：确认\n\n正文：\n　　收到。", taskMailDraft{To: "甲", Subject: "确认", Body: "　　收到。"}},
		{"收件人: 小林\n主题：确认\n\n可以。", taskMailDraft{To: "小林", Subject: "确认", Body: "可以。"}},
	} {
		got := taskAnswer(tt.raw)
		if got.pasteText() != tt.want.Body || got.Give != tt.raw || got.Code || got.Result == nil || got.Result.Kind != "mail" || got.Result.Mail == nil || *got.Result.Mail != tt.want {
			t.Errorf("draft %q: %+v", tt.raw, got)
		}
	}
}

func TestTaskMailPastePlainText(t *testing.T) {
	for _, raw := range []string{"hello", "To: A", "✅ Done · 3 checks"} {
		if taskAnswer(raw).pasteText() != raw {
			t.Fatal(raw)
		}
	}
}

func TestTaskMailFallback(t *testing.T) {
	for _, raw := range []string{
		"To: A\nSubject: call\n\nHi A\n\nTo: B\nSubject: another call\n\nHi B",
		"To: A\nSubject: call",
		"To: A\nSubject: call\nBody:",
		"Subject: call\nBody: Hello",
		"To: A\nBody: Hello",
		"To: A\nSubject: call\nHello",
		"To: A\n收件人：B\nSubject: call\nBody: Hello",
		"To: A\nSubject: call\n\nCc: B\nHello",
		"To: A\nFrom: B\nSubject: call\nBody: Hello",
		"To: A\nSubject: call\nAttachments: file\nBody: Hello",
		"Here is a draft:\nTo: A\nSubject: call\nBody: Hello",
		"To: A\u202e\nSubject: call\nBody: Hello",
		"To: A\nSubject: call\n\n   ",
		"```\nTo: A\nSubject: call\nBody: Hello\n```",
	} {
		if got := taskAnswer(raw); got.Result != nil && got.Result.Mail != nil {
			t.Errorf("unexpected mail for %q", raw)
		}
	}
}

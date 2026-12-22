package main

import (
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
)

func TestTaskResultLayouts(t *testing.T) {
	for _, tc := range []struct{ kind, text, focus string }{
		{"check", "✅ go test · 96 passed · 1.2 s\n❌ lint · 2 errors\n⏳ arm64 · pending", "2 errors"},
		{"link", "https://github.com/acme/tool/pull/123", "PR #123"},
		{"weather", "☀️ 北京 · 26°C · 晴\n最高 29° · 最低 18°", "26°C"},
		{"place", "📍 图书馆 · 620 米 · 步行 8 分钟\n东门入口\n📍 书店 · 1.2 公里 · 步行 16 分钟", "1.2 公里"},
		{"number", "🧮 3.5 km · 3,500 m", "3,500 m"},
		{"event", "📅 设计评审 · 周二 10:00 · 会议室 A", "周二 10:00"},
		{"search", "🔎 Example\nDocumentation\nhttps://example.org/docs", "Documentation"},
	} {
		t.Run(tc.kind, func(t *testing.T) {
			a := taskAnswer(tc.text)
			if a.Give != tc.text || a.Result == nil || a.Result.Kind != tc.kind {
				t.Fatalf("unexpected answer %+v", a)
			}
			for _, width := range []int{268, 460} {
				tt := ui.NewTester(func(c *ui.Context) { taskAnswerBlock(c, nil, &a, tok(c.Theme()).Text, nil) }, width, 430)
				frames(tt)
				b, ok := tt.Find(tc.focus)
				if !ok || b.W <= 0 || b.X < 0 || b.X+b.W > float32(width)+1 {
					t.Fatalf("width %d, focus %+v, texts %q", width, b, tt.Texts())
				}
			}
		})
	}
}

func TestTaskResultFallback(t *testing.T) {
	for _, s := range []string{"The forecast is 23°C", "📍 only a title", "☀️ Paris · sunny · calm", "🧮 20 · unknown", "📅 Party · 10:00\n📍 Park · 1 km", "🔎 Missing source", "🔎 Owner\nhttps://user@example.org/", "🔎 Source\nfile:///private", "📍 Station · 3 km\na\nb", "🧮 " + strings.Repeat("1", 120) + " · 2"} {
		if a := taskAnswer(s); a.Result != nil || a.Give != s {
			t.Fatalf("unexpected formatting of %q", s)
		}
	}
	if a := taskAnswer("```text\n📍 Station · 3 km\n```"); !a.Code || a.Result != nil || a.Give != "📍 Station · 3 km" {
		t.Fatalf("code %+v", a)
	}
}

func TestTaskResultSource(t *testing.T) {
	a, _, _ := newTestApp(t)
	var copied string
	a.copyText = func(s string) error { copied = s; return nil }
	const source = "https://example.org/a?x=1&y=2"
	answer := taskAnswer("📍 Library · 1 km\n" + source)
	tt := ui.NewTester(func(c *ui.Context) { taskAnswerBlock(c, a, &answer, tok(c.Theme()).Text, nil) }, 360, 310)
	frames(tt)
	click(t, tt, source)
	openMenu(t, tt, source)
	choose(t, tt, "Copy")
	if urls := tt.OpenedURLs(); len(urls) != 1 || urls[0] != source || copied != source {
		t.Fatalf("opened %q copied %q", urls, copied)
	}
}

func TestTaskSourcePreview(t *testing.T) {
	const url = "https://github.com/example/project/issues/24?view=compact#comment"
	for _, text := range []string{url, "[Title](" + url + ")", "Title\nSummary\n" + url, "🔎 Title\nSummary\n" + url} {
		a := taskAnswer(text)
		if a.Give != text || a.Result == nil || a.Result.Preview == nil {
			t.Fatalf("missing card for %q", text)
		}
		p := a.Result.Preview
		if p.Reference != "Issue #24" || p.Host != "github.com" || p.URL != url {
			t.Fatal(p)
		}
	}
	for _, text := range []string{"file:///tmp/f", "javascript:alert(1)", "https://user@example.org", "https://bad\\path", "[link](https://a@b.example)", url + "\n" + url, "https://example.org/\u202eabc"} {
		if taskAnswer(text).Result != nil {
			t.Errorf("unexpected preview for %q", text)
		}
	}
	a, _, _ := newTestApp(t)
	var copied string
	a.copyText = func(s string) error { copied = s; return nil }
	answer := taskAnswer("🔎 Test title\nSummary\n" + url)
	tt := ui.NewTester(func(c *ui.Context) { taskAnswerBlock(c, a, &answer, tok(c.Theme()).Text, nil) }, 310, 340)
	frames(tt)
	if len(tt.OpenedURLs()) != 0 {
		t.Fatal("opened without click")
	}
	click(t, tt, "Test title")
	openMenu(t, tt, "Summary")
	choose(t, tt, "Copy")
	if urls := tt.OpenedURLs(); len(urls) != 1 || urls[0] != url || copied != url {
		t.Fatalf("opened %q copied %q", urls, copied)
	}
}

func TestTaskLinkListsStayPlain(t *testing.T) {
	for _, count := range []int{2, 5, 10} {
		for _, prefix := range []string{"", "🔎 Result\n", "📍 Library · 1 km\n"} {
			lines := make([]string, count)
			for i := range lines {
				lines[i] = prefix + "https://example.org/" + itoa(i+1)
			}
			text := strings.Join(lines, "\n")
			if answer := taskAnswer(text); answer.Result != nil || answer.Give != text {
				t.Fatalf("%d links with %q should stay intact without a template: %+v", count, prefix, answer)
			}
		}
	}
}

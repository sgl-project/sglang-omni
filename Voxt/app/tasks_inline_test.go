package main

import (
	"testing"

	"github.com/egoist/mygo/ui"
)

const songsReply = "目前已生成的是第一主题的两版：\n\n- 《隅田川 · 風鈴通り》 — 2:58 — [Suno 试听](https://suno.com/song/one?x=1&y=2#start)\n- 《隅田川 · 風鈴通り》 — 3:03 — [Suno 试听](https://suno.com/song/two)"

func TestTaskInlineLinks(t *testing.T) {
	a, _, _ := newTestApp(t)
	answer := taskAnswer(songsReply)
	if answer.inline == nil || answer.copyText() != songsReply || answer.pasteText() != songsReply {
		t.Fatal("changed original reply")
	}
	for _, width := range []int{440, 268} {
		tt := ui.NewTester(func(c *ui.Context) { taskAnswerBlock(c, a, &answer, tok(c.Theme()).Text, func() {}) }, width, 390)
		frames(tt)
		if len(tt.OpenedURLs()) > 0 || !tt.HasText("•") || !tt.HasText("2:58") || !tt.HasText("3:03") {
			t.Fatal(tt.Texts())
		}
		for i, url := range []string{"https://suno.com/song/one?x=1&y=2#start", "https://suno.com/song/two"} {
			b, ok := tt.Find(url)
			if !ok {
				t.Fatal(tt.Texts())
			}
			tt.ClickAt(b.X+4, b.Y+b.H/2)
			frames(tt)
			if opened := tt.OpenedURLs(); len(opened) != i+1 || opened[i] != url {
				t.Fatalf("width=%d %v %v %v", width, b, opened, tt.Texts())
			}
		}
	}
}

func TestTaskInlineFallback(t *testing.T) {
	for _, text := range []string{"[x](javascript:abc)", "[x](file:///tmp/a)", "[x](https://name@example.org)", "![x](https://example.org)", "`[x](https://example.org)`", "https://youtu.be/jNQXAC9IVRw", "🔎 Example\nDocs\nhttps://example.org", "\x60\x60\x60go\n[x](https://example.org)\n\x60\x60\x60"} {
		if taskAnswer(text).inline != nil {
			t.Error(text)
		}
	}
	for _, text := range []string{"见[资料](https://example.org/a_(b))。", "See https://example.org/docs for details.", "[First](https://a.test) and [Second](https://b.test)"} {
		if taskAnswer(text).inline == nil {
			t.Error(text)
		}
	}
}

func TestTaskInlineSentence(t *testing.T) {
	a, _, _ := newTestApp(t)
	const url = "https://example.org/abc?q=1#song"
	answer := taskAnswer("试听[第二版](" + url + ")，时长 3:03。")
	tt := ui.NewTester(func(c *ui.Context) { taskAnswerBlock(c, a, &answer, tok(c.Theme()).Text, nil) }, 320, 300)
	frames(tt)
	if _, cardHost := tt.Find("example.org"); !tt.HasText("第二版") || !tt.HasText("时长") || cardHost {
		t.Fatal(tt.Texts())
	}
	click(t, tt, url)
	if got := tt.OpenedURLs(); len(got) != 1 || got[0] != url {
		t.Fatal(got)
	}
}

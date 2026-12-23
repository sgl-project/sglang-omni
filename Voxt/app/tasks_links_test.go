package main

import (
	"github.com/egoist/mygo/ui"
	"testing"
)

func TestTaskReplyLinks(t *testing.T) {
	a, _, _ := newTestApp(t)
	var copied string
	a.copyText = func(s string) error { copied = s; return nil }
	const first = "https://example.org/a_(b)?x=1&y=2#ref"
	const second = "http://example.net/path"
	answer := taskAnswer("见[来源](" + first + ")，也可看 " + second + "。")
	tt := ui.NewTester(func(c *ui.Context) { taskAnswerBlock(c, a, &answer, ui.Transparent, nil) }, 600, 260)
	frames(tt)
	click(t, tt, first)
	openMenu(t, tt, second)
	choose(t, tt, "Copy link")
	if urls := tt.OpenedURLs(); len(urls) != 1 || urls[0] != first || copied != second {
		t.Fatalf("opened %q, copied %q", urls, copied)
	}
	for _, bad := range []string{"file:///tmp/file", "javascript:alert(1)", "https://", "https://a@b.example", "myhttps://host"} {
		if _, end := nextTaskLink(bad); end != 0 {
			t.Errorf("linked %q", bad)
		}
	}
}

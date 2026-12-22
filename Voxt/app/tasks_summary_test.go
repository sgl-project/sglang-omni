package main

import (
	"testing"

	"github.com/egoist/mygo/ui"
)

func TestTaskSummaryCopy(t *testing.T) {
	const url = "https://github.com/example/repo/pull/18?q=a%20b#files"
	const lead = "Build complete.\n\n- Unit tests passed.\n- Review pending.\n\n"
	const text = lead + "See [changes](" + url + ")"
	a, _, _ := newTestApp(t)
	item := &taskItem{id: "sample"}
	a.tasks.items = append(a.tasks.items, item)
	var copied string
	a.copyText = func(s string) error { copied = s; return nil }
	for raw, want := range map[string]string{
		text + ".":                            lead + "See changes.",
		text:                                  lead + "See changes",
		lead + url:                            "Build complete.\n\n- Unit tests passed.\n- Review pending.",
		lead + "See " + url + " for details.": lead + "See " + url + " for details.",
	} {
		item.snap.Result = raw
		r := taskAnswer(raw)
		if r.Result == nil || r.Result.Kind != "summary" || r.Give != raw {
			t.Fatalf("lost summary %q", raw)
		}
		a.copyTaskAnswer(item.id)
		if copied != want {
			t.Fatalf("got %q want %q", copied, want)
		}
		tt := ui.NewTester(func(c *ui.Context) { taskAnswerBlock(c, a, &r, tok(c.Theme()).Text, nil) }, 310, 540)
		frames(tt)
		click(t, tt, "Copy link")
		if copied != url || len(tt.OpenedURLs()) != 0 {
			t.Fatal(copied)
		}
	}
	for _, s := range []string{"see https://user@example.org", "see https://bad\\path", "see " + url + " and " + url, "use `curl " + url + "`", "run xhttps://example.org"} {
		if taskAnswer(s).Result != nil {
			t.Fatal(s)
		}
	}
}

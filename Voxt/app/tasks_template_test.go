package main

import (
	"image"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
)

func TestTaskResultLayouts(t *testing.T) {
	for _, tc := range []struct{ kind, text, focus string }{
		{"check", "✅ go test · 96 passed · 1.2 s\n❌ lint · 2 errors\n⏳ arm64 · pending", "2 errors"},
		{"link", "https://github.com/acme/tool/pull/123", "PR #123"},
		{"weather", "☀️ 北京 · 26°C · 晴间多云，午后有短时阵雨，出门记得带伞\n最高 29° · 最低 18°", "26°C"},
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
			for _, width := range []int{220, 268, 460} {
				tt := ui.NewTester(func(c *ui.Context) { taskAnswerBlock(c, nil, &a, tok(c.Theme()).Text, nil) }, width, 430)
				frames(tt)
				b, ok := tt.Find(tc.focus)
				if !ok || b.W <= 0 || b.X < 0 || b.X+b.W > float32(width)+1 {
					t.Fatalf("width %d, focus %+v, texts %q", width, b, tt.Texts())
				}
				switch tc.kind {
				case "weather":
					symbol, found := tt.Find(a.Result.Items[0].Symbol)
					if !found || b.H > symbol.H*1.5 {
						t.Fatalf("width %d: temperature split across lines: %+v, symbol %+v", width, b, symbol)
					}
				case "place":
					title, found := tt.Find("图书馆")
					for _, label := range []string{"620 米", "东门入口"} {
						box, ok := tt.Find(label)
						if !found || !ok || box.X != title.X {
							t.Fatalf("width %d: %q at %+v does not align with title %+v", width, label, box, title)
						}
					}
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
	title, hasTitle := tt.Find("Library")
	link, hasLink := tt.Find(source)
	if !hasTitle || !hasLink || link.X != title.X {
		t.Fatalf("source %+v does not align with place %+v", link, title)
	}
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
		if a.Give != text || a.Result == nil || len(a.Result.Previews) != 1 {
			t.Fatalf("missing card for %q", text)
		}
		p := a.Result.Previews[0]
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
	click(t, tt, "Copy link")
	if copied != url || len(tt.OpenedURLs()) != 0 {
		t.Fatalf("copy clicked through: %q %q", copied, tt.OpenedURLs())
	}
	copied = ""
	click(t, tt, "Test title")
	openMenu(t, tt, "Summary")
	choose(t, tt, "Copy")
	if urls := tt.OpenedURLs(); len(urls) != 1 || urls[0] != url || copied != url {
		t.Fatalf("opened %q copied %q", urls, copied)
	}
}

func TestTaskLinkListLimits(t *testing.T) {
	for _, count := range []int{2, 3, 5, 6, 10} {
		for _, prefix := range []string{"", "🔎 Result\n", "📍 Library · 1 km\n"} {
			wantLinks := prefix != "📍 Library · 1 km\n"
			lines := make([]string, count)
			for i := range lines {
				lines[i] = prefix + "https://example.org/" + itoa(i+1)
			}
			text := strings.Join(lines, "\n")
			answer := taskAnswer(text)
			if answer.Give != text || (answer.Result != nil) != wantLinks || wantLinks && len(answer.Result.Previews) != count {
				t.Fatalf("%d links with %q: want links=%v, got %+v", count, prefix, wantLinks, answer)
			}
		}
	}
}

func TestTaskDeveloperLinks(t *testing.T) {
	a, _, _ := newTestApp(t)
	const pr = "https://github.com/example/engine/pull/37"
	const run = "https://github.com/example/engine/actions/runs/78"
	const docs = "https://pkg.go.dev/net/http"
	const summary = "The failing Linux check needs a newer compiler. Keep the pinned toolchain for other platforms and rerun all integration tests after upgrading."
	for _, text := range []string{pr + "\n" + run, "[Fix](" + pr + ")\n[Build](" + run + ")"} {
		if r := taskAnswer(text); r.Result == nil || len(r.Result.Previews) != 2 || r.Give != text {
			t.Fatalf("pair %q", text)
		}
	}
	text := "🔎 Fix\n" + pr + "\n🔎 Build\n" + summary + "\n" + run + "\n🔎 Documentation\n" + docs
	r := taskAnswer(text)
	if r.Result == nil || len(r.Result.Previews) != 3 || r.Give != text {
		t.Fatal("incomplete results")
	}
	for _, width := range []int{268, 460} {
		tt := ui.NewTester(func(c *ui.Context) { taskAnswerBlock(c, a, &r, tok(c.Theme()).Text, nil) }, width, 480)
		frames(tt)
		pos := func(label string) ui.Rect {
			b, ok := tt.Find(label)
			if !ok {
				t.Fatalf("missing %s %v", label, tt.Texts())
			}
			return b
		}

		if pos(pr).Y != pos(run).Y || pos(pr).Y != pos(docs).Y {
			t.Fatal("links stacked")
		}
		click(t, tt, "Next link")
		frames(tt)
		b := pos(run)
		if b.W < 200 || b.X < -1 || b.X+b.W > float32(width)+1 || pos(summary).Y+pos(summary).H > b.Y+b.H {
			t.Fatalf("build card %v, summary %v", b, pos(summary))
		}
		click(t, tt, "Build")
		tt.Scroll(b.X+20, b.Y+20, 1000, 0)
		frames(tt)
		click(t, tt, "Documentation")
		if urls := tt.OpenedURLs(); len(urls) != 2 || urls[0] != run || urls[1] != docs {
			t.Fatalf("opened %q", urls)
		}
		tt.Scroll(45, b.Y+20, -1000, 0)
		frames(tt)
		if pos(pr).X < -1 {
			t.Fatal("could not return to first result")
		}
	}
}

func TestTaskLongSourceRows(t *testing.T) {
	a, _, _ := newTestApp(t)
	var copied string
	a.copyText = func(s string) error { copied = s; return nil }
	var lines []string
	for i := 1; i <= 10; i++ {
		lines = append(lines, itoa(i)+". Tool "+itoa(i)+" — https://example.org/docs/"+itoa(i))
	}
	lines[2] = "3. Tool 3 — https://github.com/org/repo/pull/17"
	raw := strings.Join(lines, "\n")
	r := taskAnswer(raw)
	if r.Give != raw || r.Result == nil || len(r.Result.Previews) != 10 {
		t.Fatalf("incomplete list %+v", r)
	}
	tt := ui.NewTester(func(c *ui.Context) { taskAnswerBlock(c, a, &r, tok(c.Theme()).Text, nil) }, 290, 940)
	frames(tt)
	if _, ok := tt.Find("github.com/org/repo"); !ok {
		t.Fatalf("missing repository path %q", tt.Texts())
	}
	first, ok := tt.Find("Tool 1")
	last, found := tt.Find("Tool 10")
	if !ok || !found || last.Y <= first.Y || last.X != first.X {
		t.Fatalf("first %v last %v: %q", first, last, tt.Texts())
	}
	click(t, tt, "Copy link")
	if copied != "https://example.org/docs/1" || len(tt.OpenedURLs()) != 0 {
		t.Fatalf("list copy: %q %q", copied, tt.OpenedURLs())
	}
	click(t, tt, "Tool 10")
	openMenu(t, tt, "Tool 2")
	choose(t, tt, "Copy")
	if urls := tt.OpenedURLs(); len(urls) != 1 || urls[0] != "https://example.org/docs/10" || copied != "https://example.org/docs/2" {
		t.Fatalf("opened %q copied %q", urls, copied)
	}
	if taskAnswer(raw+"\nKeep this explanation.").Result != nil {
		t.Fatal("dropped trailing text")
	}
}

func TestTaskYouTubeSource(t *testing.T) {
	const id = "aB0_y-tX876"
	for _, raw := range []string{
		"https://www.youtube.com/watch?v=" + id + "&t=2s",
		"https://youtube.com/shorts/" + id,
		"https://m.youtube.com/embed/" + id + "?start=45",
		"https://youtu.be/" + id + "?si=abc",
	} {
		r := singleTaskSource(raw)
		if r == nil || len(r.Previews) != 1 || r.Previews[0].VideoID != id || r.Previews[0].URL != raw {
			t.Errorf("video not preserved %q", raw)
		}
	}
	for _, raw := range []string{
		"https://youtube.com.evil.test/watch?v=" + id,
		"https://youtube.com@evil.test/watch?v=" + id,
		"https://user@youtube.com/watch?v=" + id,
		"https://youtube.com:9000/watch?v=" + id,
		"https://youtube.com/watch?v=" + id + "&v=" + id,
		"https://youtube.com/watch?v=" + id + "&%76=other",
		"https://youtube.com/watch?v=" + id + "!",
		"https://youtube.com/watch?v=short",
		"https://youtube.com/watch?other=" + id,
		"https://youtube.com/shorts/" + id + "/extra",
		"https://youtube.com/embed/" + id + "?v=" + id,
		"https://youtu.be/" + id + "?v=" + id,
		"https://youtu.be/embed/" + id,
		"https://youtu.be/%61B0_y-tX876",
		"https://youtu.be/" + id + "/",
		"https://music.youtube.com/watch?v=" + id,
	} {
		if taskYouTubeID(taskSourceURL(raw)) != "" {
			t.Errorf("unexpected video %q", raw)
		}
	}
}

type taskVideoTestActions struct {
	tasksActions
	requests []string
	cover    *ui.Bitmap
}

func (a *taskVideoTestActions) taskVideoCover(id string) (*ui.Bitmap, bool) {
	return a.cover, a.cover == nil && len(a.requests) > 0
}

func (a *taskVideoTestActions) loadTaskVideoCover(id string) {
	a.requests = append(a.requests, id)
}

func TestTaskVideoCard(t *testing.T) {
	const raw = "https://www.youtube.com/watch?v=jNQXAC9IVRw&t=4s"
	const answer = "[Me at the zoo](" + raw + ")"
	a, _, _ := newTestApp(t)
	var copied string
	a.copyText = func(s string) error { copied = s; return nil }
	actions := &taskVideoTestActions{tasksActions: a}
	r := taskAnswer(answer)
	if r.Give != answer || r.Result == nil {
		t.Fatal("lost original answer")
	}
	tt := ui.NewTester(func(c *ui.Context) { taskAnswerBlock(c, actions, &r, tok(c.Theme()).Text, nil) }, 268, 480)
	frames(tt)
	if len(actions.requests) != 0 || len(tt.OpenedURLs()) != 0 {
		t.Fatal("opening a saved task contacted YouTube")
	}
	click(t, tt, "Load thumbnail")
	frames(tt)
	if len(actions.requests) != 1 || actions.requests[0] != "jNQXAC9IVRw" || len(tt.OpenedURLs()) != 0 || !has(tt, "Loading thumbnail…") {
		t.Fatalf("thumbnail requests %q, opened %q, view %v", actions.requests, tt.OpenedURLs(), tt.Texts())
	}
	actions.cover = ui.NewBitmap(image.NewRGBA(image.Rect(0, 0, 32, 18)))
	frames(tt)
	if has(tt, "Load thumbnail") || has(tt, "Loading thumbnail…") || len(actions.requests) != 1 {
		t.Fatal("cached thumbnail should not request another download")
	}
	click(t, tt, "Copy link")
	if copied != raw || len(tt.OpenedURLs()) != 0 {
		t.Fatalf("copied %q, opened %q", copied, tt.OpenedURLs())
	}
	click(t, tt, "Me at the zoo")
	if urls := tt.OpenedURLs(); len(urls) != 1 || urls[0] != raw {
		t.Fatalf("opened %q", urls)
	}
}

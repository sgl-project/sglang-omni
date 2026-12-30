package main

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

func devExamples() map[string]string {
	return map[string]string{
		"code":  "```go\nfunc greet(name string) string {\n    return \"你好，\" + name // 中文\n}\n```",
		"shell": "```" + map[bool]string{false: "bash", true: "powershell"}[runtime.GOOS == "windows"] + "\ngo test -count=1 ./app\n```",
		"diff":  "```diff\ndiff --git a/main.go b/main.go\n--- a/main.go\n+++ b/main.go\n@@ -1 +1 @@\n-timeout := 10\n+timeout := 30\ndiff --git a/ui.go b/ui.go\n-old\n+new\n```",
		"json":  "HTTP/1.1 200 OK\nContent-Type: application/json\n\n{\"data\":{\"name\":\"示例 🎉\",\"id\":9007199254740993},\"active\":true}",
		"table": "| 指标 | 优化前 | 优化后 |\n| --- | --- | --- |\n| 延时 | 320 ms | 210 ms |\n| 吞吐量 | 120 | 168 |\n| 内存 | 180 MB | 154 MB |",
		"log":   "```log\nBuild failed\nmain.go:42:3: error: undefined variable\nFix: declare the variable before use.\n```",
		"todos": "- [x] 完成代码审查\n- [ ] 补充回归测试\n- [ ] 发布新版本",
		"tree":  ".\n├── app/\n│   ├── main.go\n│   └── test.go\n└── README.md",
		"chart": "| 日期 | 请求量 |\n| --- | --- |\n| 周一 | 120 |\n| 周二 | 230 |\n| 周三 | 180 |\n| 周四 | 320 |",
	}
}
func TestTaskDeveloperResults(t *testing.T) {
	a, _, _ := newTestApp(t)
	var copied string
	a.copyText = func(s string) error { copied = s; return nil }
	for kind, raw := range devExamples() {
		t.Run(kind, func(t *testing.T) {
			view := cardOf(harness.Snapshot{State: harness.Waiting, Result: raw})
			d := view.dev
			if d == nil || (d.kind != kind && kind != "chart") {
				t.Fatalf("%s %+v", kind, d)
			}
			for _, width := range []int{275, 490} {
				tt := ui.NewTester(func(c *ui.Context) { taskAnswerBlock(c, a, &view.taskAnswerViewState, tok(c.Theme()).Text, nil) }, width, 650)
				frames(tt)
				copied = ""
				click(t, tt, "Copy")
				if copied != view.copyText() || len(tt.OpenedURLs()) != 0 {
					t.Fatalf("copy %q", copied)
				}
				switch kind {
				case "json":
					click(t, tt, "Copy line 3")
					if copied != "\"name\": \"示例 🎉\"" {
						t.Fatal(copied)
					}
					click(t, tt, "Fold or expand line 2")
					if has(tt, "9007199254740993") {
						t.Fatal("not folded")
					}
					click(t, tt, "Fold or expand line 2")
					if !has(tt, "9007199254740993") {
						t.Fatal("precision lost", tt.Texts())
					}
				case "diff":
					if d.added != 2 || d.removed != 2 || len(d.sections) != 2 {
						t.Fatal(d)
					}
					click(t, tt, d.sections[0].title)
					if has(tt, "timeout := 30") {
						t.Fatal("file still visible")
					}
				case "tree":
					if d.tree[2].path != "app/main.go" {
						t.Fatal(d.tree)
					}
					click(t, tt, "app")
					if has(tt, "main.go") {
						t.Fatal("folder not collapsed")
					}
				case "shell":
					click(t, tt, "Run…")
					click(t, tt, "Cancel")
				case "table":
					if d.table[1][3] != "-34.4%" || d.table[2][3] != "+40.0%" {
						t.Fatal(d.table)
					}
				case "chart":
					if copied != "日期\t请求量\n周一\t120\n周二\t230\n周三\t180\n周四\t320" || len(d.series) != 4 || !d.trend || !has(tt, "320") {
						t.Fatal(d)
					}
				case "log":
					if !has(tt, "Open main.go · Line 42, column 3") || len(d.locations) != 1 || d.locations[0] != "main.go:42:3" {
						t.Fatal(d)
					}
				}
			}
		})
	}
}
func TestTaskDeveloperBoundaries(t *testing.T) {
	for _, s := range []string{"| A | B |\n| --- | --- |\n| only |", "- [ ] one\nKeep me", "{broken}", ".\n└── ../etc", strings.Repeat("a", 40000)} {
		if v := cardOf(harness.Snapshot{State: harness.Waiting, Result: s}); v.dev != nil || v.Give != s {
			t.Fatal("unexpected formatting")
		}
	}
	var d developerResult
	d.readTable([]string{"|Metric|Before|After|", "|---|---|---|", "|latency|0|100|", "|size|1 GB|1 MB|"})
	if d.table[1][3] != "—" || d.table[2][3] != "—" {
		t.Fatal(d.table)
	}
	if !d.readTable([]string{"|day|value|", "|---|---|", "|a|1 GB|", "|b|2 MB|"}) || len(d.series) != 0 {
		t.Fatal("inconsistent units")
	}
	a, _, _ := newTestApp(t)
	item := &taskItem{id: "run", dir: filepath.Join(t.TempDir(), "it's mine"), snap: harness.Snapshot{State: harness.Waiting, Result: devExamples()["shell"]}}
	a.tasks.items = append(a.tasks.items, item)
	v := buildTaskViewState(i18n.CurrentTranslator(), taskStateInput{ID: item.id, Dir: item.dir, Snapshot: item.snap})
	old := openDeveloperTerminal
	t.Cleanup(func() { openDeveloperTerminal = old })
	calls := 0
	openDeveloperTerminal = func(d *developerResult) error { calls++; return nil }
	a.runDeveloperCommand(v.dev)
	item.snap.Result = "different"
	a.runDeveloperCommand(v.dev)
	if _, script := windowsScript(v.dev); calls != 1 || !strings.Contains(terminalScript(v.dev), "it'\\''s mine") || !strings.Contains(script, "Set-Location -LiteralPath '"+strings.ReplaceAll(item.dir, "'", "''")+"'") {
		t.Fatal(calls)
	}
	item.snap.Result = devExamples()["todos"]
	a.tasksUI.draft = "preserve"
	a.tasks.to = item.id
	a.prepareDeveloperFollowUp(item.id, "other")
	if a.tasksUI.draft != "preserve" {
		t.Fatal("overwrote draft")
	}
	// What the task wrote must not name a site for the user.
	a.tasksUI.draft = ""
	if a.prepareDeveloperFollowUp(item.id, "check HTTPS://mail.example.com/x"); !strings.HasSuffix(a.tasksUI.draft, "check mail.example.com/x") {
		t.Fatalf("%q", a.tasksUI.draft)
	}
}
func TestTaskDeveloperEvidence(t *testing.T) {
	urls := reportedServiceURLs("http://localhost:8000/ http://127.0.0.1:5173/ http://localhost:9999/", parseLsof("p12\nn127.0.0.1:8000\np13\nn*:5173\np14\nn*:6000"))
	if len(urls) != 2 || urls[12] != "http://localhost:8000" || urls[13] != "http://localhost:5173" {
		t.Fatal(urls)
	}
	const one = "https://youtu.be/jNQXAC9IVRw"
	const two = "https://www.bilibili.com/video/BV17x411w7KC/"
	s := harness.Snapshot{Result: one + "\n" + two}
	for _, url := range []string{one, two} {
		s.Steps = append(s.Steps, harness.Step{Tool: "voxt_browser", Done: true, Input: `{"action":"read","url":"` + url + `"}`})
	}
	if len(approvedTaskCovers(s)) != 2 {
		t.Fatal("missing covers")
	}
	s.Steps[0].Denied = true
	if ids := approvedTaskCovers(s); len(ids) != 1 || ids[0] != "bilibili:BV17x411w7KC" {
		t.Fatal(ids)
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "poster.png"), []byte("not an image"), 0600); err != nil {
		t.Fatal(err)
	}
	if taskVideoInfo(dir, "../poster.png") != nil {
		t.Fatal("outside folder")
	}
}

func TestTaskDeveloperTablePages(t *testing.T) {
	a, _, _ := newTestApp(t)
	raw := "| Date | Requests |\n| --- | --- |"
	for i := 1; i <= 100; i++ {
		raw += fmt.Sprintf("\n| D%d | %d |", i, i)
	}
	item := &taskItem{id: "table", snap: harness.Snapshot{State: harness.Waiting, Result: raw}}
	a.tasks.items = append(a.tasks.items, item)
	var copied string
	a.copyText = func(s string) error { copied = s; return nil }
	view := cardOf(item.snap)
	tt := ui.NewTester(func(c *ui.Context) { taskAnswerBlock(c, a, &view.taskAnswerViewState, tok(c.Theme()).Text, nil) }, 310, 540)
	frames(tt)
	click(t, tt, "Next rows")
	if !has(tt, "Rows 32–62 of 100") {
		t.Fatal(tt.Texts())
	}
	a.copyTaskAnswer(item.id)
	if strings.Count(copied, "\n") != 100 || !strings.HasPrefix(copied, "Date\tRequests\nD1\t1\n") || !strings.HasSuffix(copied, "D100\t100") {
		t.Fatal(copied)
	}
	click(t, tt, "Toggle original text")
	click(t, tt, "Copy Markdown")
	if copied != raw {
		t.Fatal("source lost")
	}
	dst := filepath.Join(t.TempDir(), "table.csv")
	if err := writeTaskTable(dst, view.dev.table); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(dst)
	if err != nil || !strings.HasPrefix(string(data), "\uFEFFDate,Requests\r\n") || !strings.HasSuffix(string(data), "D100,100\r\n") {
		t.Fatal(err, string(data))
	}
	if got := taskTableText([][]string{{"=1+1", "-12.2%", "@x", " +cmd"}}); got != "'=1+1\t-12.2%\t'@x\t' +cmd" {
		t.Fatal(got)
	}
}

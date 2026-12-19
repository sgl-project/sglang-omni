package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

func TestFileResult(t *testing.T) {
	const request = "把A点TXT的内容改成V四。"
	const claim = "已将 a.txt 的内容从 V2 改成 V4。"
	for _, test := range []struct {
		name, words, answer, write string
		caution                    bool
	}{
		{"read only", request, claim, "", true},
		{"second line", request, "处理好了。\n" + claim, "", true},
		{"claim after heading", request, "处理好了。\n\n记录如下\n" + claim, "", true},
		{"claim followed by code", request, claim + "\n\n```text\n" + claim + "\n```", "", true},
		{"duplicate claim", request, claim + "\n\n" + claim, "", true},
		{"second paragraph", request, "处理好了。\n\n" + claim, "", true},
		{"code", request, "这是示例。\n\n```text\n" + claim + "\n```", "", false},
		{"written", request, claim, "V4", false},
		{"same contents", "把 a.txt 改成 V2", "a.txt 已经是 V2，无需修改。", "", false},
		{"already correct", "把 a.txt 改成 V2", "已检查 a.txt，内容已经是 V2，无需修改。", "", false},
		{"same bytes written", "把 a.txt 改成 V2", "已将 a.txt 改成 V2。", "V2", false},
		{"remote", "请修改远端 a.txt", claim, "", false},
		{"no tools", "请翻译：修改 a.txt", claim, "", false},
		{"read failed", request, claim, "", false},
		{"ordinary answer", "读一下 a.txt", "a.txt 的内容是 V2。", "", false},
		{"quoted edit", "读一下 a.txt", claim, "", false},
		{"no local target", "改一下远程记录", claim, "", false},
		{"ordinary progress", request, "正在检查 a.txt 的内容。", "", false},
		{"other file", request, "已将 b.txt 改成 V4。", "", false},
		{"nested answer", request, "已将 sub/a.txt 改成 V4。", "", false},
		{"spoken result", request, "已经把A点TXT改为V四。", "", true},
		{"symlink", request, claim, "", false},
		{"removed", request, claim, "", false},
		{"nested", "请把 sub/a.txt 改成 V4", claim, "", false},
		{"two files", "请把 a.txt 和 b.txt 改成 V4", claim, "", false},
		{"not observed", "请把 b.txt 改成 V4", "已将 b.txt 改成 V4。", "", false},
		{"English", "Update a.txt to V4", "Updated a.txt from V2 to V4.", "", true},
	} {
		t.Run(test.name, func(t *testing.T) {
			dir := t.TempDir()
			path := filepath.Join(dir, "a.txt")
			if err := os.WriteFile(path, []byte("V2"), 0600); err != nil {
				t.Fatal(err)
			}
			stamp := time.Unix(1700000000, 0)
			if err := os.Chtimes(path, stamp, stamp); err != nil {
				t.Fatal(err)
			}
			if test.name == "symlink" {
				if err := os.Rename(path, path+".real"); err != nil {
					t.Fatal(err)
				}
				if err := os.Symlink(path+".real", path); err != nil {
					t.Fatal(err)
				}
			}
			bridge := newTasks(harness.Config{Dir: dir})
			events := make(chan news, 4)
			bridge.out = events
			conversation := &talk{dsh: harness.New(bridge.cfg)}
			one := &task{shown: shown{ID: "t1", Title: test.words}, talk: conversation}
			bridge.all[one.ID] = one
			bridge.order = []string{one.ID}
			bridge.begin(one, order{Task: test.words})
			defer conversation.dsh.Close()
			snapshot := harness.Snapshot{State: harness.Waiting, Result: test.answer, Steps: []harness.Step{
				{Tool: "bash", Detail: "ls -la", Done: true},
				{Tool: "glob", Detail: "**/*", Done: true},
				{Tool: "read", Detail: "a.txt", Done: true},
				{Tool: "bash", Detail: "xxd a.txt", Done: true},
				{Tool: "bash", Detail: "xxd .trash/undo-example/a.txt", Done: true},
			}}
			switch test.name {
			case "remote":
				snapshot.Steps[2].Detail = "/elsewhere/a.txt"
			case "no tools":
				snapshot.Steps = nil
			case "read failed":
				snapshot.Steps[2].Failed = true
			}
			if test.write != "" {
				if err := os.WriteFile(path, []byte(test.write), 0600); err != nil {
					t.Fatal(err)
				}
				snapshot.Steps = append(snapshot.Steps, harness.Step{Tool: "write", Detail: "a.txt", Done: true})
			}
			if test.name == "removed" {
				if err := os.Rename(path, path+".moved"); err != nil {
					t.Fatal(err)
				}
				path += ".moved"
			}
			progress := snapshot
			progress.State, progress.Result = harness.Working, ""
			progress.Said = []harness.Said{{Text: test.answer, Reply: true}}
			bridge.follow(conversation, progress)
			update := <-events
			bridge.follow(conversation, snapshot)
			event := <-events
			disk, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("steps=%d disk=%q page=%q voice=%q state=%q", len(snapshot.Steps), disk, one.Line, event.Text, event.State)
			if update.Type != "progress" || update.Text != event.Text {
				t.Fatal("progress and final result disagree")
			}
			if event.State != "waiting" || one.State != "waiting" || event.Type != "end" || one.Line != event.Text || event.Shown != (one.Shown != "") {
				t.Fatal("unexpected task state or extra result")
			}
			if test.write != "" && string(disk) != test.write {
				t.Fatal("unexpected write result")
			}
			if test.caution {
				wantBoard := ""
				switch test.name {
				case "claim followed by code":
					wantBoard = "```text\n" + claim + "\n```"
				case "claim after heading":
					wantBoard = "记录如下"
				}
				if one.Shown != wantBoard {
					t.Fatalf("board = %q, want %q", one.Shown, wantBoard)
				}
				if string(disk) != "V2" || (!strings.Contains(event.Text, "无法确认") && !strings.Contains(event.Text, "couldn't confirm")) {
					t.Error("relayed an unverified file change")
				}
			} else if say, show := harness.Split(test.answer); event.Text != say || one.Shown != show {
				t.Error("changed unrelated answer or observed edit")
			}
			replay := make(chan news, 1)
			bridge.setLink(replay)
			if got := <-replay; got.Text != event.Text {
				t.Fatal("reconnect changed result")
			}
		})
	}
}

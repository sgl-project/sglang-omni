package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

const noDiffNote = "No changes detected in the task folder"

// Feed a synthetic model reply and read-only tool events to the actual card.
// A reply neither verifies a write nor creates a file change.
func TestTasksFileObservation(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	dir := folderOf(t, a, map[string]string{"a.txt": "V2", ".trash/undo-example/a.txt": "V3"})
	item := send(t, a, tt, "Set a.txt to V4")
	change(a, item, func(s *harness.Snapshot) {
		s.Steps = []harness.Step{
			{Tool: "bash", Detail: "ls -la", Done: true},
			{Tool: "glob", Detail: "**/*", Done: true},
			{Tool: "read", Detail: "a.txt", Done: true},
			{Tool: "bash", Detail: "xxd a.txt", Done: true},
			{Tool: "bash", Detail: "xxd .trash/undo-example/a.txt", Done: true},
		}
	})
	const claim = "Updated a.txt from V2 to V4."
	answer(a, item, claim)
	tt = openListedTask(t, a, tt, item)
	b, err := os.ReadFile(filepath.Join(dir, "a.txt"))
	t.Logf("reply=%q steps=%d disk=%q files=%q resultReady=%t observation=%t", item.snap.Result, len(item.snap.Steps), b, filesOf(item), hasExact(tt, "Result ready"), hasExact(tt, noDiffNote))
	if err != nil || string(b) != "V2" || len(item.files) != 0 || item.reports() || !hasExact(tt, claim) || has(tt, "Undo file changes…") {
		t.Fatal("reply changed the file, the diff or the answer")
	}
	if !item.noDiff || hasExact(tt, noDiffNote) || hasExact(tt, "Result ready") {
		t.Fatal("empty comparison must stay internal")
	}
	readCard := func() taskViewState {
		data, err := json.Marshal(item.saved(time.Now()))
		if err != nil {
			t.Fatal(err)
		}
		var saved savedTask
		if err = json.Unmarshal(data, &saved); err != nil {
			t.Fatal(err)
		}
		return buildTaskViewState(i18n.CurrentTranslator(), a.taskInput(saved.item(), time.Now()))
	}
	if v := readCard(); v.Note != "" || v.Status != "Model reply" || v.Give != claim || taskRowLine(v) != claim {
		t.Fatal("unexpected note or missing reply on reload")
	}
	a.talkToTask(item.id)
	send(t, a, tt, "Try again")
	change(a, item, func(s *harness.Snapshot) { s.Steps = []harness.Step{{Tool: "bash", Done: true}} })
	folderOf(t, a, map[string]string{"a.txt": "V4"})
	stamp := time.Unix(1720000000, 0)
	if err := os.Chtimes(filepath.Join(dir, "a.txt"), stamp, stamp); err != nil {
		t.Fatal(err)
	}
	answer(a, item, claim)
	frames(tt)
	v := readCard()
	b, err = os.ReadFile(filepath.Join(dir, "a.txt"))
	t.Logf("retry reply=%q disk=%q files=%q note=%q", item.snap.Result, b, filesOf(item), v.Note)
	if err != nil || string(b) != "V4" || filesOf(item) != "changed a.txt" || v.Note == noDiffNote || !item.reports() || len(v.Turns) != 1 || v.Turns[0].Give != claim || hasExact(tt, noDiffNote) {
		t.Fatal("mixed observations across turns")
	}
}

func TestTasksFileObservationLimits(t *testing.T) {
	for _, kind := range []string{"missing before", "missing after", "plain chat", "read only", "failed edit", "unrelated file", "late scan"} {
		t.Run(kind, func(t *testing.T) {
			a, tt, _ := newTasksApp(t)
			dir := folderOf(t, a, map[string]string{"a.txt": "V2"})
			item := send(t, a, tt, "Check the folder")
			if kind != "plain chat" {
				change(a, item, func(s *harness.Snapshot) {
					step := harness.Step{Tool: "read", Done: true}
					if kind == "failed edit" {
						step.Tool, step.Failed = "edit", true
					}
					s.Steps = []harness.Step{step}
				})
			}
			var late []func()
			switch kind {
			case "missing before":
				item.before = nil
			case "missing after":
				if err := os.Rename(dir, dir+"-gone"); err != nil {
					t.Fatal(err)
				}
			case "unrelated file":
				item.target, item.field = panelNotes, "field"
				folderOf(t, a, map[string]string{"other.txt": "other"})
			case "late scan":
				a.postQueue = func(fn func()) { late = append(late, fn) }
			}
			answer(a, item, "Checked.")
			if kind == "late scan" {
				a.postQueue = nil
				a.talkToTask(item.id)
				send(t, a, tt, "Continue")
				answer(a, item, "More.")
				if len(late) == 0 {
					t.Fatal("scan not held")
				}
				for _, fn := range late {
					fn()
				}
			}
			frames(tt)
			v := buildTaskViewState(i18n.CurrentTranslator(), a.taskInput(item, time.Now()))
			want := kind == "read only" || kind == "failed edit"
			if item.noDiff != want || v.Note != "" || v.Problem != nil || v.Tone != toneWait || v.Give != item.snap.Result {
				t.Fatalf("note=%q tone=%q", v.Note, v.Tone)
			}
			if kind == "unrelated file" && (filesOf(item) != "new other.txt" || !a.canInsertTask(item)) {
				t.Fatal("lost real change")
			}
		})
	}
}

func TestTasksRefusedWriteObservation(t *testing.T) {
	for _, tool := range []string{"write", "edit", "mixed"} {
		t.Run(tool, func(t *testing.T) {
			a, tt, _ := newTasksApp(t)
			folderOf(t, a, map[string]string{"a.txt": "before"})
			item := send(t, a, tt, "Update a.txt")
			change(a, item, func(s *harness.Snapshot) {
				s.Steps = []harness.Step{{Tool: tool, Detail: "a.txt", Denied: true}}
				if tool == "mixed" {
					s.Steps[0].Tool = "write"
					s.Steps = append(s.Steps, harness.Step{Tool: "bash", Done: true})
				}
			})
			answer(a, item, "Cancelled.")
			tt = openListedTask(t, a, tt, item)
			if !hasExact(tt, "Cancelled.") || hasExact(tt, noDiffNote) || item.noDiff != (tool == "mixed") {
				t.Fatal(tt.Texts())
			}
		})
	}
}

package main

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

func TestTasksHistoryScrollsUnderToolbar(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	const height = 500
	tt.SetSize(windowWidth, height)
	now := time.Now().AddDate(0, 0, -1)
	for i := range tasksBatch + 5 {
		a.tasks.items = append(a.tasks.items, &taskItem{id: "t" + itoa(i), snap: harness.Snapshot{
			Words: []string{"history " + itoa(i)}, State: harness.Waiting, Started: now, Ended: now,
		}})
	}
	frames(tt)
	start, ok := tt.Find("Vocode settings")
	if !ok {
		t.Fatal("missing toolbar")
	}
	scroll := func(dy float32) {
		tt.Scroll(windowWidth*3/4, height-60, 0, dy)
		frames(tt)
		if r, ok := tt.Find("Vocode settings"); !ok || r != start {
			t.Fatalf("toolbar moved: %v to %v", start, r)
		}
	}
	visible := func(label string) {
		t.Helper()
		if r, ok := tt.Find(label); !ok || r.Y < start.Y+start.H || r.Y+r.H > height {
			t.Fatalf("%s not visible: %v", label, r)
		}
	}
	scroll(3000)
	visible("Show 5 older tasks")
	click(t, tt, "Show 5 older tasks")
	frames(tt)
	scroll(3000)
	visible("history 24")
	scroll(-3000)
	visible("history 0")
}

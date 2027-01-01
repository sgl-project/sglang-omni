package main

import (
	"strings"
	"testing"
)

func TestSessionSwitchKeepsWindowFrame(t *testing.T) {
	for _, mode := range []string{"draft", "done", "resized"} {
		t.Run(mode, func(t *testing.T) {
			r := newPanelRig(t)
			a := r.a
			a.setSessionsOn(true)
			a.boxIn(panelNotes)
			first := a.slot
			a.newSession()
			second := a.slot
			a.panel.win.area = ovTestArea
			a.panelListen()
			id := ""
			if mode != "draft" {
				item := r.begin("report")
				answer(a, item, "done")
				id = item.id
				a.panelShowTask(id)
			}
			if mode == "resized" {
				a.resizeTaskCard(cardEdgeBottom, 0, 100)
				a.endTaskResize()
			}
			if !a.taskInFront() {
				t.Fatal("task not active")
			}
			f := a.panelFrame()
			r.tt.SetSize(f.Width, f.Height)
			frames(r.tt)
			if got := a.panelFrame(); got != f {
				t.Fatalf("task after layout %v, want %v", got, f)
			}
			text := strings.Repeat("Longer text for the second draft. ", 12)
			for i, s := range []int{first, second, first, second} {
				a.switchSession(s)
				a.box.area = ovTestArea
				if !a.box.open || a.slot != s || a.taskInFront() {
					t.Fatal("not in rewrite", s)
				}
				g := a.boxFrame()
				b := hudTester(a.boxView, g.Width, g.Height)
				frames(b)
				if i == 1 {
					b.SetFocused(true)
					b.Type(text)
					frames(b)
				}
				if got := a.boxFrame(); g != f || got != f {
					t.Errorf("Rewrite %d before layout %v, after %v, want task frame %v", s, g, got, f)
				}
				if s == second && a.boxTextContent() != text {
					t.Fatal("second draft not preserved")
				}
			}
			a.switchTaskSession(id)
			if got := a.panelFrame(); !a.taskInFront() || got != f {
				t.Fatalf("return to task %v, want %v", got, f)
			}
		})
	}
}

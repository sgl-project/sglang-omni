package main

import (
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func newSGLiveSettingsApp(t *testing.T) (*app, *ui.Tester) {
	t.Helper()
	a, _, tt := newTestApp(t)
	fakeTasks(t, a)
	a.tasks.sglive = true
	a.updateSettings(func(s *settings.Settings) { s.Features.TaskTold = false })
	a.navigate("/settings/experiments")
	frames(tt)
	return a, tt
}

// TestSGLiveSettingsSection: the permissions are the gateway's, so the rows
// claim nothing about them, whatever Voxt itself may do.
func TestSGLiveSettingsSection(t *testing.T) {
	a, tt := newSGLiveSettingsApp(t)
	for _, allowed := range []bool{false, true} {
		a.perms.access = allowed
		frames(tt)
		state := a.experimentalSettingsModel().SGLive
		if state == nil {
			t.Fatal("no SGLive section with a gateway")
		}
		for _, row := range []permissionRowViewState{state.ScreenRecording, state.Accessibility} {
			if row.Known || row.Allowed || !row.Open || row.Ask {
				t.Fatalf("Voxt allowed=%t: the row claims to know the gateway's permission: %+v", allowed, row)
			}
		}
	}
	if !has(tt, "Screen Recording") || !has(tt, "Accessibility") {
		t.Fatalf("SGLive section: %q", tt.Texts())
	}

	a.tasks.sglive = false
	frames(tt)
	if a.experimentalSettingsModel().SGLive != nil || has(tt, "Screen Recording") {
		t.Fatal("the SGLive section shows without a gateway")
	}
}

// TestTaskToldOther: what the user agreed to for DeepSeek Harness says
// nothing about the screen, and the other way round.
func TestTaskToldOther(t *testing.T) {
	for _, sglive := range []bool{true, false} {
		a, tt, runs := newTasksApp(t)
		a.updateSettings(func(s *settings.Settings) { s.Features.TaskTold, s.Features.TaskToldSGLive = true, !sglive })
		a.tasks.sglive = sglive
		a.recheckTaskTold()
		a.tasksUI.draft = "open the calendar"
		a.sendTask()
		frames(tt)
		if len(*runs) != 0 || len(a.tasks.items) != 0 {
			t.Fatalf("sglive=%t: sent before the user was told", sglive)
		}
		blocks := a.tasksPageModel(time.Now()).Blocks
		i := slices.IndexFunc(blocks, func(b taskFixViewState) bool { return b.Action == taskFixTold })
		if i < 0 || (blocks[i].Model == "SGLive") != sglive || strings.Contains(blocks[i].Text, "pictures of your whole screen") != sglive {
			t.Fatalf("sglive=%t: notice %+v", sglive, blocks)
		}
		a.fixTask("", taskFixTold)
		a.recheckTaskTold()
		if f := a.settings.Get().Features; !f.TaskTold || f.TaskToldSGLive != sglive {
			t.Fatalf("sglive=%t: Got it was not kept: %+v", sglive, f)
		}
	}
}

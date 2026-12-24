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
	a.updateSettings(func(s *settings.Settings) { s.Features.TasksOn, s.Features.TaskTold = false, false })
	a.navigate("/settings/experimental")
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
	if !has(tt, "Tasks with SGLive") || has(tt, "Tasks with DeepSeek Harness") || !has(tt, "Screen Recording") || !has(tt, "Accessibility") {
		t.Fatalf("SGLive section: %q", tt.Texts())
	}

	a.tasks.sglive = false
	frames(tt)
	if a.experimentalSettingsModel().SGLive != nil || has(tt, "Tasks with SGLive") || has(tt, "Screen Recording") {
		t.Fatal("the SGLive section shows without a gateway")
	}
}

func TestSGLiveFirstTurnOn(t *testing.T) {
	const question = "Let SGLive see your screen?"
	features := func(a *app) settings.Features { return a.settings.Get().Features }
	turnOn := map[string]func(a *app, tt *ui.Tester){
		"Experimental": func(_ *app, tt *ui.Tester) {
			if err := tt.ClickControl("Tasks with SGLive"); err != nil {
				t.Fatal(err)
			}
		},
		"Shown features": func(a *app, _ *ui.Tester) {
			a.navigate("/settings/general")
			a.setFeatureShown("tasks", true)
		},
	}
	leave := map[string]func(a *app, tt *ui.Tester){
		"Cancel": func(_ *app, tt *ui.Tester) { click(t, tt, "Cancel") },
		"Escape": func(_ *app, tt *ui.Tester) { tt.Key(0, ui.KeyEscape) },
		"close Settings": func(a *app, tt *ui.Tester) {
			a.settingsOpen = false
			frames(tt)
			a.navigate("/settings/experimental")
		},
	}
	for from, on := range turnOn {
		for how, off := range leave {
			t.Run(from+", "+how, func(t *testing.T) {
				a, tt := newSGLiveSettingsApp(t)
				on(a, tt)
				frames(tt)
				if !has(tt, question) || features(a).TasksOn || features(a).TaskTold {
					t.Fatalf("turned on before the user was told: %+v", features(a))
				}
				off(a, tt)
				frames(tt)
				if has(tt, question) || features(a).TasksOn || features(a).TaskTold {
					t.Fatalf("not left off: %+v", features(a))
				}
				on(a, tt)
				frames(tt)
				if !has(tt, question) {
					t.Fatal("not asked again")
				}
				click(t, tt, "Turn on")
				if f := features(a); has(tt, question) || !f.TasksOn || !f.TaskTold || !f.TaskToldSGLive {
					t.Fatalf("not turned on: %+v", f)
				}
				a.setTasksOn(false)
				a.setTasksOn(true)
				frames(tt)
				if has(tt, question) || !features(a).TasksOn {
					t.Fatal("asked a second time")
				}
			})
		}
	}
	t.Run("DeepSeek Harness", func(t *testing.T) {
		a, tt := newSGLiveSettingsApp(t)
		a.tasks.sglive = false
		a.setTasksOn(true)
		frames(tt)
		if has(tt, question) || !features(a).TasksOn {
			t.Fatal("the switch without a gateway changed")
		}
	})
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

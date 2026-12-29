package main

import (
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestWindowsDocumentTaskViews(t *testing.T) {
	for _, locale := range []string{"en", "zh-Hans"} {
		tr := i18n.NewTranslator(locale)
		input := tasksViewStateInput{Documents: true, Missing: true}
		view := buildTasksViewState(tr, input)
		if len(view.Blocks) != 1 || view.Blocks[0].Action != taskFixSetup || !strings.Contains(view.Blocks[0].Text, "313 MB") ||
			!strings.Contains(view.Blocks[0].Text, harness.WindowsVersion) || len(view.Examples) != 4 || view.PermissionHint {
			t.Fatalf("%s setup: %+v", locale, view.Blocks)
		}
		from, to := taskExampleSelection(tr, view.Examples[0])
		if string([]rune(view.Examples[0])[from:to]) != tr.T("Beijing") {
			t.Error("example selection")
		}
		input.Missing = false
		input.Model = "fixture"
		input.Address = "https://fixture.test/v1"
		view = buildTasksViewState(tr, input)
		if len(view.Blocks) != 1 || view.Blocks[0].Text != documentTaskNotice(tr) || view.Blocks[0].Address != input.Address || view.Ready {
			t.Error("missing sharing notice")
		}
		input.Told = true
		if len(buildTasksViewState(tr, input).Blocks) != 0 {
			t.Error("still blocked after consent")
		}
		if b := documentSetupBlock(tr, taskSetup{lookupErr: harness.ErrDesktopInvalid}); !b.Warn || b.Action != "" {
			t.Error("offered to replace a foreign folder")
		}
		if b := documentSetupBlock(tr, taskSetup{err: errSetupDisk}); !b.Warn || b.Action != taskFixStorage {
			t.Error("missing storage action")
		}
	}
}

func TestDocumentTaskController(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.documentTasks = true
	a.updateSettings(func(s *settings.Settings) {
		s.Features.TaskComputer = true
		s.Features.TaskTold = true
		s.Features.TaskAccount = settings.TaskAccountChrome
		s.Features.TaskRememberMail = true
	})
	a.recheckTaskTold()
	if a.prefs.Features.TaskTold {
		t.Fatal("accepted a different provider's consent")
	}
	if computer, remember, account := a.taskBrowserSettings(); computer || remember || account != "" {
		t.Fatal("imported desktop access")
	}
	if state := a.tasksSettingsModel(); !state.Documents || state.Computer || len(state.Permissions) != 0 || state.RememberMail || state.Chrome {
		t.Fatalf("desktop controls exposed: %+v", state)
	}
	if got := a.taskInstallDir(harness.ErrNotInstalled); got != filepath.Join(a.harnessDir(), "desktop", harness.WindowsVersion) {
		t.Error("shared installer path")
	}
	a.fixTask("", taskFixTold)
	a.recheckTaskTold()
	if !a.prefs.Features.TaskTold || !a.prefs.Features.TaskToldDocuments {
		t.Error("folder consent lost")
	}
	if a.tasksPageModel(time.Now()).PermissionHint {
		t.Error("desktop access hint")
	}
	a.documentTasks = false
	a.recheckTaskTold()
	if a.prefs.Features.TaskTold {
		t.Error("folder consent granted desktop access")
	}
}

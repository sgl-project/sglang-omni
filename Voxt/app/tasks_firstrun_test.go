package main

// The first use of tasks, and what stands in the way.

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// newFirstRunApp is the app as a newcomer opens Tasks: no DeepSeek
// Harness, no key, not told, no shortcut. What tasks post waits in a
// queue the test runs (drain).
func newFirstRunApp(t *testing.T) (*app, *firstRunRig) {
	t.Helper()
	a, _, tt := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) { s.Features.TasksOn = true })
	a.homeDir = t.TempDir()
	r := &firstRunRig{t: t, a: a, queue: make(chan func(), 100)}
	a.postQueue = func(fn func()) { r.queue <- fn }
	old := diskFree
	diskFree = func(string) int64 { return 10 << 30 } // whatever this disk has
	t.Cleanup(func() { diskFree = old })
	a.newTaskRun = func(cfg harness.Config) taskRun {
		r.run = &fakeTask{cfg: cfg, changes: make(chan struct{}), snap: harness.Snapshot{State: harness.Waiting}}
		return r.run
	}
	tt.SetSize(windowWidth, 1400)
	a.navigate(tasksPath)
	frames(tt)
	r.drain(func() bool { return a.tasks.missing })
	return a, r
}

type firstRunRig struct {
	t     *testing.T
	a     *app
	queue chan func()
	run   *fakeTask
}

// drain runs what was posted until done holds.
func (r *firstRunRig) drain(done func() bool) {
	r.t.Helper()
	late := time.After(5 * time.Second)
	for !done() {
		select {
		case fn := <-r.queue:
			fn()
		case <-late:
			r.t.Fatal("what was waited for did not come")
		}
	}
}

func blockTexts(view tasksViewState) []string {
	var out []string
	for _, b := range view.Blocks {
		out = append(out, b.Text+" ["+b.Button+"]")
	}
	return out
}

// TestTasksFirstRun walks a newcomer from an empty Tasks page to the first
// task: each thing in the way is one line with the button that solves it,
// in order, and Send stays grey until none is left.
func TestTasksFirstRun(t *testing.T) {
	a, r := newFirstRunApp(t)
	view := a.tasksPageModel(time.Now())
	if want := []string{"Install the DeepSeek Harness app for tasks (376 MB). [Install]"}; !slices.Equal(blockTexts(view), want) {
		t.Fatalf("blocks %q", blockTexts(view))
	}
	if len(view.Examples) != 4 || !view.NoKeys || view.Hint != "" || view.Settings != "Task folder: ~/Voxt Tasks" {
		t.Errorf("examples %q, no keys %v, hint %q, settings %q", view.Examples, view.NoKeys, view.Hint, view.Settings)
	}

	// A click installs the desktop app in the user’s Applications folder.
	var dir string
	release := make(chan struct{})
	old := installHarness
	installHarness = func(ctx context.Context, to, previous string, progress func(done, total int64)) error {
		dir = to
		if previous != "" {
			return errors.New("unexpected update")
		}
		progress(30000000, 90000000)
		<-release
		bin := filepath.Join(to, "DeepSeek Harness.app/Contents/Resources/runtime/cli/bin/dsh")
		if err := os.MkdirAll(filepath.Dir(bin), 0o755); err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(to, "DeepSeek Harness.app/Contents/Info.plist"), []byte("<plist><dict><key>CFBundleShortVersionString</key><string>"+harness.DesktopVersion+"</string></dict></plist>"), 0o600); err != nil {
			return err
		}
		return os.WriteFile(bin, nil, 0o755)
	}
	t.Cleanup(func() { installHarness = old })
	a.fixTask("", taskFixSetup)
	r.drain(func() bool { return a.tasks.setup.total > 0 })
	view = a.tasksPageModel(time.Now())
	if b := view.Blocks[0]; b.Text != "Setting up DeepSeek Harness… 30 of 90 MB" || b.Button != "Cancel" || b.Progress < 0.3 || !view.Ticking {
		t.Errorf("downloading: %+v", b)
	}
	close(release)
	r.drain(func() bool { return !a.tasks.setup.busy && !a.tasks.missing })
	if dir != filepath.Join(a.homeDir, "Applications") {
		t.Errorf("set up in %q", dir)
	}
	// Choose the destination before showing the file access notice.
	view = a.tasksPageModel(time.Now())
	if b := blockTexts(view); len(b) != 1 || b[0] != "The model must support streaming and tool calls. [Choose task model]" {
		t.Fatalf("after the setup: %q", b)
	}
	a.keys = &memKeys{m: map[string]string{"llm.deepseek": "sk-test"}}
	a.tasksShown()
	r.drain(func() bool { return !a.tasks.noKey })
	// An example goes into the draft: it is not sent.
	a.chooseTaskExample(view.Examples[1])
	wantDraft := platformText("How much free disk space does this Mac have?")
	end := len([]rune(wantDraft))
	if a.tasksUI.draft != wantDraft || !a.tasksUI.focusDraft || r.run != nil || *a.tasksUI.draftSel != [2]int{end, end} {
		t.Errorf("example: draft %q, sent %v, selection %v", a.tasksUI.draft, r.run, a.tasksUI.draftSel)
	}
	if start, end := taskExampleSelection(i18n.CurrentTranslator(), view.Examples[0]); string([]rune(view.Examples[0])[start:end]) != "Beijing" {
		t.Errorf("the words to change: %d–%d", start, end)
	}
	zh := i18n.NewTranslator("zh-Hans")
	weather := taskExampleList(zh)[0].Text
	start, end := taskExampleSelection(zh, weather)
	if weather != "查一下北京这周的天气" || string([]rune(weather)[start:end]) != "北京" {
		t.Errorf("weather example %q selected %d–%d", weather, start, end)
	}
	if a.tasksPageModel(time.Now()).Ready {
		t.Error("ready before Got it")
	}
	a.fixTask("", taskFixTold)
	if !a.tasksPageModel(time.Now()).Ready {
		t.Fatalf("not ready: %q", blockTexts(a.tasksPageModel(time.Now())))
	}
	a.sendTask()
	r.drain(func() bool { return r.run != nil })
	if view = a.tasksPageModel(time.Now()); len(view.Examples) != 0 || len(view.Tasks) != 1 {
		t.Errorf("after the first task: %d examples, %d tasks", len(view.Examples), len(view.Tasks))
	}
}

// TestTasksSetupProblems: a setup that fails says why in one line, with
// what solves it; one without room does not start.
func TestTasksSetupProblems(t *testing.T) {
	for _, c := range []struct {
		err          error
		text, button string
	}{
		{harness.ErrDownload, "Could not download DeepSeek Harness. Check the network.", "Try again"},
		{harness.ErrDamaged, "The download of DeepSeek Harness was damaged.", "Try again"},
		{harness.ErrUnsupported, i18n.Platform("DeepSeek Harness does not run on this Mac.", "DeepSeek Harness requires Windows x64."), ""},
		{errors.New("permission denied"), "Could not set up DeepSeek Harness.", "Try again"},
	} {
		a, r := newFirstRunApp(t)
		old := installHarness
		installHarness = func(context.Context, string, string, func(int64, int64)) error { return c.err }
		a.fixTask("", taskFixSetup)
		r.drain(func() bool { return !a.tasks.setup.busy })
		installHarness = old
		if b := a.tasksPageModel(time.Now()).Blocks[0]; b.Text != c.text || b.Button != c.button || !b.Warn {
			t.Errorf("%v: %+v", c.err, b)
		}
	}
	a, r := newFirstRunApp(t)
	old := installHarness
	installHarness = func(context.Context, string, string, func(int64, int64)) error {
		t.Error("unexpected download")
		return nil
	}
	t.Cleanup(func() { installHarness = old })
	free := int64(50 << 20)
	diskFree = func(dir string) int64 {
		if dir != filepath.Join(a.homeDir, "Applications") {
			t.Errorf("checked the wrong disk: %s", dir)
		}
		return free
	}
	a.fixTask("", taskFixSetup)
	r.drain(func() bool { return !a.tasks.setup.busy })
	a.postQueue = nil
	now := time.Now().Add(tasksLookAgainEvery)
	view := a.tasksPageModel(now)
	if b := view.Blocks[0]; !view.Ticking || b.Text != "DeepSeek Harness needs about 1536 MB of free disk." || b.Action != taskFixStorage {
		t.Errorf("no room: %+v", b)
	}

	free = harness.InstallSpace
	view = a.tasksPageModel(now.Add(tasksLookAgainEvery))
	if b := view.Blocks[0]; b.Action != taskFixSetup || view.Ticking || a.tasks.setup.busy {
		t.Fatalf("after freeing space: %+v", b)
	}
}

// TestTasksFolderAndDisk: a folder the user chose that went away stops a
// task from starting, with Choose a folder; a disk almost full stops a task
// from starting, with Free up space.
func TestTasksFolderAndDisk(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	gone := filepath.Join(a.homeDir, "Reports")
	a.updateSettings(func(s *settings.Settings) { s.Features.TaskDir = gone })
	a.tasksUI.draft = "make a report"
	a.sendTask()
	view := a.tasksPageModel(time.Now())
	if len(*runs) != 0 || view.Problem == nil || view.Problem.Text != "The folder ~/Reports is not there any more." || a.tasksUI.draft != "make a report" {
		t.Fatalf("folder gone: %d sent, %+v, draft %q", len(*runs), view.Problem, a.tasksUI.draft)
	}
	frames(tt)
	chosen := filepath.Join(a.homeDir, "Work")
	_ = os.MkdirAll(chosen, 0o755)
	old := chooseFolder
	chooseFolder = func(_ *app, _, _ string, then func(string)) { then(chosen) }
	t.Cleanup(func() { chooseFolder = old })
	click(t, tt, "Choose a folder…")
	if view = a.tasksPageModel(time.Now()); a.tasksDir() != chosen || view.Problem != nil {
		t.Errorf("after Choose: %q, %+v", a.tasksDir(), view.Problem)
	}

	oldFree := diskFree
	diskFree = func(string) int64 { return 10 << 20 }
	t.Cleanup(func() { diskFree = oldFree })
	a.sendTask()
	view = a.tasksPageModel(time.Now())
	if len(*runs) != 0 || view.Problem == nil || view.Problem.Text != "The disk is almost full." || view.Problem.Action != taskFixStorage || a.tasksUI.draft != "make a report" {
		t.Errorf("disk full: %d sent, %+v, draft %q", len(*runs), view.Problem, a.tasksUI.draft)
	}
}

func TestTasksUpdateRequiresPermission(t *testing.T) {
	block := taskSetupBlock(i18n.CurrentTranslator(), taskSetup{lookupErr: harness.ErrDesktopOld, err: os.ErrPermission})
	if !block.Warn || block.Action != "" || block.Text != "Voxt cannot update this installation. Open DeepSeek Harness and check for updates." {
		t.Fatalf("update: %+v", block)
	}
}

func TestTasksDesktopRuntime(t *testing.T) {
	a, r := newFirstRunApp(t)
	bundle := filepath.Join(a.homeDir, "Applications", "DeepSeek Harness.app")
	bin := filepath.Join(bundle, "Contents/Resources/runtime/cli/bin/dsh")
	if err := os.MkdirAll(filepath.Dir(bin), 0o755); err != nil {
		t.Fatal(err)
	}
	version := func(v string) {
		t.Helper()
		plist := "<plist><dict><key>CFBundleShortVersionString</key><string>" + v + "</string></dict></plist>"
		if err := os.WriteFile(filepath.Join(bundle, "Contents", "Info.plist"), []byte(plist), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	old := installHarness
	installHarness = func(context.Context, string, string, func(int64, int64)) error {
		t.Error("downloaded a second copy")
		return nil
	}
	t.Cleanup(func() { installHarness = old })
	for _, tc := range []struct {
		version string
		want    error
	}{
		{"0.2.3", harness.ErrDesktopOld},
		{"0.3.0-rc.1", harness.ErrDesktopOld},
		{"unknown", harness.ErrDesktopUnknown},
		{harness.DesktopVersion, harness.ErrDesktopInvalid}, // missing launcher
	} {
		version(tc.version)
		a.tasksShown()
		r.drain(func() bool { return a.tasks.setup.lookupErr == tc.want })
		if b := a.tasksPageModel(time.Now()).Blocks[0]; !b.Warn || b.Action == taskFixSetup || (b.Action == taskFixUpdate) != (tc.want == harness.ErrDesktopOld) || b.Text == "" {
			t.Errorf("unexpected setup for %s: %+v", tc.version, b)
		}
	}
	if err := os.WriteFile(bin, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if runtime.GOOS == "windows" {
		a.connectTaskRuntime()
		rejectMacTaskRuntime(t, a, bin)
		return
	}
	a.fixTask("", taskFixSetup) // stale action after an update
	r.drain(func() bool { return !a.tasks.setup.busy && a.tasks.noKey })
	if got, err := a.harnessBinary(); err != nil || got != bin {
		t.Fatalf("runtime after update: %q, %v", got, err)
	}
	a.keys = &memKeys{m: map[string]string{"llm.deepseek": "sk-test"}}
	cfg, err := a.taskConfig(a.ownTasksDir(), a.prefs.Features.TaskModel)
	if err != nil {
		t.Fatal(err)
	}
	a.newTaskRun = nil
	run := a.taskRunFor(cfg)
	t.Cleanup(run.Close)
	if err := run.SayWithBackup("hello", "", "", ""); err != nil {
		t.Fatal(err)
	}
	timeout := time.After(15 * time.Second)
	for run.Snapshot().State.Busy() {
		select {
		case <-run.Changes():
		case <-timeout:
			t.Fatal("desktop verification timed out")
		}
	}
	snap := run.Snapshot()
	if snap.State != harness.Failed || snap.Err != harness.ErrDesktopInvalid {
		t.Fatalf("unsigned desktop launch: %+v", snap)
	}
	if problem := taskFailure(i18n.CurrentTranslator(), snap, false); problem == nil || !problem.Warn || problem.Action == taskFixSetup {
		t.Fatalf("unsafe fallback after signature failure: %+v", problem)
	}
	dir := filepath.Join(a.harnessDir(), "runtime")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	managed := filepath.Join(dir, "deepseek-harness-sdk-runtime-macos-arm64")
	if err := os.WriteFile(managed, nil, 0o755); err != nil {
		t.Fatal(err)
	}
	if got, err := a.harnessBinary(); err != nil || got != bin {
		t.Fatalf("legacy runtime took precedence: %q, %v", got, err)
	}
}

// Tasks shows from the first launch, with no switch in the window; the
// settings file can leave it out.
func TestTasksShowsByDefault(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.findHarness = func() (string, error) { return "/dsh", nil }
	a.saveKeys(hotkey.Task, 0, "RightShift")
	check := func(on bool) {
		t.Helper()
		frames(tt)
		if a.settings.Get().Features.TasksOn != on || a.pageHidden(tasksPath) == on {
			t.Fatalf("Tasks switch and sidebar disagree, want enabled=%t", on)
		}
		for _, id := range []string{"go/tasks"} {
			if slices.ContainsFunc(a.commandList(), func(c command) bool { return c.id == id }) != on {
				t.Fatalf("%s visibility, want %t", id, on)
			}
		}
		plan := a.hotkeyPlan()
		if slices.ContainsFunc(plan.Bindings, func(b proto.HotkeyBinding) bool { return b.ID == hotkey.Task }) != on {
			t.Fatalf("task shortcut registration, want %t", on)
		}
	}
	check(true)
	a.navigate("/settings/experiments")
	frames(tt)
	if _, ok := tt.Find("Sessions"); !ok || a.shownPath() != "/settings/experiments" {
		t.Fatalf("Experiments: %q", tt.Texts())
	}
	a.navigate("/home")
	click(t, tt, "Vocode")
	if a.shownPath() != tasksPath {
		t.Fatal("could not start setup from the sidebar")
	}
	view := a.tasksPageModel(time.Now())
	if view.Hint == "" || view.Settings != "Task folder: "+homeShort(a.tasksDir(), a.homeDir) {
		t.Fatalf("show the shortcut only in the composer: %q, %q", view.Hint, view.Settings)
	}
	setTasksOn(a, false)
	check(false)
	if a.prefs.Features.Task.Keys != "RightShift" {
		t.Fatal("without Tasks the shortcut's preference is lost")
	}
	if a.navigate(tasksPath); a.shownPath() != "/home" {
		t.Fatalf("the hidden page opens %s", a.shownPath())
	}
}

func TestTaskKeyReturnsToDraft(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	a.keys = &memKeys{m: map[string]string{}}
	a.updateSettings(func(s *settings.Settings) { s.Features.TaskTold = false })
	a.navigate("/home")
	win := &fakeWindow{}
	a.life = win
	a.taskSpoken("Shorten this", "meeting notes", panelNotes, "field", "")
	if !a.tasks.noKey {
		t.Fatal("the first spoken draft did not offer key setup")
	}
	a.fixTask("", taskFixKey)
	if !win.visible || !a.provDlg.open {
		t.Error("the floating panel did not bring the key dialog forward")
	}
	frames(tt)
	if !has(tt, "API key") || !has(tt, "Get a key") || !has(tt, "For Vocode") ||
		slices.Contains(tt.Texts(), "Address") || slices.Contains(tt.Texts(), "Model") || slices.Contains(tt.Texts(), "Test connection") {
		t.Error("Tasks should offer just the key, without the language model editor")
	}
	a.provDlg.key = "  "
	click(t, tt, "Save")
	if !a.provDlg.open || a.provDlg.err == "" || !a.tasks.noKey {
		t.Fatal("a blank key left setup or marked the task ready")
	}
	// A check started before Save can finish after the draft reopens.
	var lateCheck func()
	a.postQueue = func(fn func()) { lateCheck = fn }
	a.tasksShown()
	a.postQueue = nil
	a.provDlg.key = "sk-test"
	click(t, tt, "Save")
	lateCheck()
	if _, exists := a.setupOf(local.LLM, taskKeyProvider); exists || a.taskKey(a.prefs.Features.TaskModel) != "sk-test" {
		t.Fatal("saving a task key must not enable a new general language model")
	}
	if a.tasks.noKey {
		t.Fatal("an earlier check hid the saved key")
	}
	frames(tt)
	if a.tasks.noKey || a.tasksPageModel(time.Now()).Ready {
		t.Fatal("saving the key must still leave the file access notice")
	}
	a.fixTask("", taskFixTold)
	if a.shownPath() != tasksPath || a.provDlg.open || !a.tasksPageModel(time.Now()).Ready {
		t.Fatalf("expected a ready draft after saving the key, got %s (%s)", a.shownPath(), a.provDlg.err)
	}
	if a.tasksUI.draft != "Shorten this" || a.tasks.selection.Text != "meeting notes" || a.tasks.field != "field" || len(*runs) != 0 {
		t.Fatal("saving the key must preserve the draft and selection without sending")
	}
}

func TestTaskKeyKeepsLanguageModelSettings(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	custom := settings.Provider{ID: taskKeyProvider, Model: "my-model", Endpoint: "https://example.org/v1"}
	a.updateSettings(func(s *settings.Settings) { s.Providers.LLM = []settings.Provider{custom} })
	a.fixTask("", taskFixKey)
	if !has(tt, "DeepSeek in Models shares this key. Check its custom address before replacing the key.") || slices.Contains(tt.AccessLabels(), "Remove saved key") {
		t.Fatal("missing shared key warning or offered key deletion")
	}
	a.provDlg.key = "replacement"
	click(t, tt, "Save")
	if got, _ := a.setupOf(local.LLM, taskKeyProvider); !reflect.DeepEqual(got, custom) || a.taskKey(a.prefs.Features.TaskModel) != "replacement" {
		t.Fatal("updating the task key changed the language model setup or lost the key")
	}
	a.navigate(remotePath)
	a.openProviderDialog(local.LLM, taskKeyProvider)
	if !has(tt, "Address") || !has(tt, "Model") || !has(tt, "Test connection") {
		t.Fatal("the regular provider editor lost its controls")
	}
}

func TestTaskWarmupWaitsForNotice(t *testing.T) {
	a, _, runs := newTasksApp(t)
	a.updateSettings(func(s *settings.Settings) { s.Features.TaskTold = false })
	a.taskKeyPressed()
	if len(*runs) != 0 {
		t.Fatal("started Harness before the user acknowledged file access")
	}
	a.fixTask("", taskFixTold)
	a.taskKeyPressed()
	if len(*runs) != 1 {
		t.Fatal("expected warmup after acknowledgement")
	}
}

func TestTasksResetAndResume(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	item := send(t, a, tt, "first")
	a.resetSettings()
	if !a.prefs.Features.TasksOn || !a.tasksBusy() {
		t.Fatal("reset hid a busy task")
	}
	answer(a, item, "done")
	setTasksOn(a, false)
	if item.run != nil {
		t.Fatal("disabled feature retained dsh")
	}
	setTasksOn(a, true)
	a.updateSettings(func(s *settings.Settings) { s.Features.TaskTold = false })
	a.continueTask(item.id)
	if item.run != nil || item.sending {
		t.Fatal("continued without accepting the notice")
	}
}

func TestResetWhileTasksActive(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	a.tasks.setup.busy = true
	a.resetSettings()
	if !a.prefs.Features.TasksOn {
		t.Fatal("reset during installation")
	}
	a.tasks.setup.busy = false
	item := send(t, a, tt, "run service")
	run := item.run.(*fakeTask)
	run.services = []harness.Service{{Name: "worker", PID: 4402}}
	answer(a, item, "done")
	a.resetSettings()
	if !a.prefs.Features.TasksOn || item.run != run {
		t.Fatal("reset hid a service")
	}
	click(t, tt, "Stop process 4402")
	a.resetSettings()
	if !a.prefs.Features.TasksOn || item.run != nil || !slices.Contains(run.did, "close") {
		t.Fatal("reset did not close idle process")
	}
}

func TestTasksQuitDuringSetup(t *testing.T) {
	a, _ := newFirstRunApp(t)
	old := installHarness
	t.Cleanup(func() { installHarness = old })
	start, done := make(chan struct{}), make(chan struct{})
	installHarness = func(ctx context.Context, dir, previous string, progress func(int64, int64)) error {
		close(start)
		select {
		case <-ctx.Done():
		case <-time.After(3 * time.Second):
		}
		close(done)
		return ctx.Err()
	}
	a.setUpHarness(taskFixSetup)
	select {
	case <-start:
	case <-time.After(3 * time.Second):
		t.Fatal("setup did not start")
	}
	a.closeTasks()
	select {
	case <-done:
	default:
		a.tasks.setup.cancel()
		<-done
		t.Fatal("quit did not wait for cleanup")
	}
}

func TestTasksNewerDesktop(t *testing.T) {
	t.Run("user", func(t *testing.T) { checkNewerDesktop(t, false) })
	t.Run("system", func(t *testing.T) { checkNewerDesktop(t, true) })
}

func checkNewerDesktop(t *testing.T, system bool) {
	a, r := newFirstRunApp(t)
	shared := filepath.Join(a.homeDir, "Applications")
	if system {
		old := taskSystemApplications
		t.Cleanup(func() { taskSystemApplications = old })
		taskSystemApplications = filepath.Join(t.TempDir(), "Applications")
		shared = taskSystemApplications
	}
	write := func(dir, version string) string {
		t.Helper()
		bundle := filepath.Join(dir, "DeepSeek Harness.app")
		bin := filepath.Join(bundle, "Contents/Resources/runtime/cli/bin/dsh")
		if err := os.MkdirAll(filepath.Dir(bin), 0755); err != nil {
			t.Fatal(err)
		}
		plist := "<plist><dict><key>CFBundleShortVersionString</key><string>" + version + "</string></dict></plist>"
		if err := os.WriteFile(filepath.Join(bundle, "Contents", "Info.plist"), []byte(plist), 0600); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(bin, nil, 0755); err != nil {
			t.Fatal(err)
		}
		return bin
	}
	newer := write(shared, "1.0.0")
	if runtime.GOOS == "windows" {
		// Check both the shared and the private install locations.
		a.connectTaskRuntime()
		rejectMacTaskRuntime(t, a, newer)
		write(shared, "unknown")
		if _, err := harness.FindRuntime(shared); err != harness.ErrDesktopUnknown {
			t.Fatalf("unrecognized desktop: %v", err)
		}
		private := write(a.taskInstallDir(harness.ErrDesktopUnknown), harness.DesktopVersion)
		rejectMacTaskRuntime(t, a, private)
		return
	}
	if got, err := a.harnessBinary(); got != newer || err != nil {
		t.Fatalf("newer shared desktop: %q, %v", got, err)
	}
	write(shared, "unknown")
	a.tasksShown()
	r.drain(func() bool { return a.tasks.setup.lookupErr == harness.ErrDesktopUnknown })
	b := a.tasksPageModel(time.Now()).Blocks[0]
	if b.Action != taskFixCompatible {
		t.Fatalf("unknown desktop: %+v", b)
	}
	old := installHarness
	t.Cleanup(func() { installHarness = old })
	calls := 0
	installHarness = func(ctx context.Context, dir, previous string, progress func(int64, int64)) error {
		calls++
		if previous != "" || dir != filepath.Join(a.harnessDir(), "desktop", harness.DesktopVersion) {
			return errors.New("wrong installation target")
		}
		if calls == 1 {
			return harness.ErrDownload
		}
		return nil
	}
	a.fixTask("", taskFixUpdate)
	r.drain(func() bool { return !a.tasks.setup.busy })
	if calls != 0 {
		t.Fatal("stale update changed the user's copy")
	}
	a.fixTask("", b.Action)
	r.drain(func() bool { return !a.tasks.setup.busy })
	b = a.tasksPageModel(time.Now()).Blocks[0]
	if calls != 1 || b.Action != taskFixCompatible || b.Button != "Try again" {
		t.Fatalf("retry: %+v", b)
	}
	a.fixTask("", b.Action)
	r.drain(func() bool { return !a.tasks.setup.busy })
	if calls != 2 || a.tasks.setup.err != nil {
		t.Fatalf("setup %d: %v", calls, a.tasks.setup.err)
	}
	want := write(a.taskInstallDir(harness.ErrDesktopUnknown), harness.DesktopVersion)
	if got, err := a.harnessBinary(); got != want || err != nil {
		t.Fatalf("compatible copy %s: %v", got, err)
	}
	if _, err := harness.FindRuntime(shared); err != harness.ErrDesktopUnknown {
		t.Fatalf("changed shared app: %v", err)
	}

}

// A copied .app can have a valid plist but must never be a Windows runtime.
func rejectMacTaskRuntime(t *testing.T, a *app, bin string) {
	t.Helper()
	if a.findHarness == nil || a.documentTasks != (runtime.GOARCH == "amd64") {
		t.Fatal("unexpected Windows task runtime")
	}
	// An existing private directory keeps discovery out of the real Windows install folders.
	if err := os.MkdirAll(a.taskInstallDir(nil), 0o755); err != nil {
		t.Fatal(err)
	}
	if got, err := a.harnessBinary(); got != "" || err != harness.ErrDesktopInvalid {
		t.Fatalf("accepted a Mac launcher: %q, %v", got, err)
	}
	for _, path := range []string{bin, filepath.ToSlash(bin)} {
		if err := harness.VerifyDesktop(t.Context(), path); err != harness.ErrDesktopInvalid {
			t.Fatalf("accepted a Mac launcher %q: %v", path, err)
		}
	}
}

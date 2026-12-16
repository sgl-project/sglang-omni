package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"image/png"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
	"github.com/sgl-project/sglang-omni/Voxt/internal/transfer"
)

func transferFrame(t *testing.T, tt *ui.Tester, name string) {
	t.Helper()
	dir := os.Getenv("VOXTNEW_SNAPSHOTS")
	if dir == "" {
		return
	}
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(filepath.Join(dir, "sync-"+name+".png"))
	if err != nil {
		t.Fatal(err)
	}
	if err := png.Encode(f, tt.Image()); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestSettingsTransferUI(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 720)
	file := filepath.Join(t.TempDir(), "Voxt.voxtsettings")
	oldSave, oldOpen := chooseExportFile, chooseSettingsFile
	chooseExportFile = func(_ *app, _, _ string, then func(string)) { then(file) }
	chooseSettingsFile = func(_ *app, then func(string)) { then(file) }
	t.Cleanup(func() { chooseExportFile, chooseSettingsFile = oldSave, oldOpen })
	a.updateSettings(func(s *settings.Settings) { s.Features.Rewrite.Prompt = "Keep technical terms." })
	a.navigate("/settings/storage")
	click(t, tt, "Manage sync…")
	if !has(tt, "Export settings…") || !has(tt, "Personal dictionaries") {
		t.Fatal(firstTexts(tt))
	}
	transferFrame(t, tt, "settings")
	click(t, tt, "Shortcut mappings")
	if !slices.Contains(a.transferUI.config.Sections, transfer.Shortcuts) {
		box, _ := tt.Find("Shortcut mappings")
		t.Fatal("shortcut option was not selected", box, a.transferUI.config.Sections)
	}
	click(t, tt, "Export settings…")
	data, err := os.ReadFile(file)
	if err != nil || !bytes.Contains(data, []byte("Keep technical terms.")) || !bytes.Contains(data, []byte("shortcuts")) {
		t.Fatal("export result", err, a.transferUI.status, "prompt present", bytes.Contains(data, []byte("Keep technical terms.")), "shortcut section present", bytes.Contains(data, []byte("shortcuts")))
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.Rewrite.Prompt = "Local text." })
	click(t, tt, "Import settings…")
	if !has(tt, "Keep local") || !has(tt, "Use incoming") || a.transferUI.draft == nil || a.transferUI.draft.valid {
		t.Fatal(firstTexts(tt))
	}
	if a.prefs.Features.Rewrite.Prompt != "Local text." {
		t.Fatal("preview wrote preferences")
	}
	transferFrame(t, tt, "conflict")
	click(t, tt, "Use incoming")
	if !a.transferUI.draft.valid {
		t.Fatal("unresolved after choice")
	}
	click(t, tt, "Apply settings")
	if a.prefs.Features.Rewrite.Prompt != "Keep technical terms." || a.lib.settings.Get().Features.Rewrite.Prompt != a.prefs.Features.Rewrite.Prompt {
		t.Fatalf("stale preference %q %q", a.prefs.Features.Rewrite.Prompt, a.transferUI.status)
	}
	scrollSettingsToText(tt, "Version history")
	click(t, tt, "Version history")
	if len(a.transferUI.history) != 1 {
		t.Fatal(a.transferUI.status)
	}
	scrollSettingsToText(tt, "Review restore")
	click(t, tt, "Review restore")
	if a.transferUI.draft == nil {
		t.Fatal("review did not open", a.transferUI.status)
	}
	frames(tt)
	transferFrame(t, tt, "restore")
	click(t, tt, "Restore this version")
	if a.prefs.Features.Rewrite.Prompt != "Local text." {
		t.Fatal("undo failed", a.transferUI.status, a.transferUI.draft != nil, a.transferUI.busy, a.settingsOpen)
	}
	a.updateSettings(func(s *settings.Settings) { s.General.Language = "zh-Hans" })
	a.applyLocale()
	frames(tt)
	if !has(tt, "导出配置…") || !has(tt, "配置文件") {
		t.Fatal(firstTexts(tt))
	}
	mixed, ok := tt.Find("App 和网站规则")
	plain, found := tt.Find("个人词典")
	if !ok || !found || plain.W <= 0 || mixed.W <= plain.W {
		t.Fatalf("mixed-script text does not span its runs: mixed %+v, plain %+v", mixed, plain)
	}
	transferFrame(t, tt, "zh")
}

func TestSettingsTransferRefresh(t *testing.T) {
	a, _, _ := newTestApp(t)
	ctx := t.Context()
	a.loadSnippets()
	a.loadDict()
	before, err := transfer.Read(ctx, a.transferPath())
	if err != nil {
		t.Fatal(err)
	}
	src := before.Clone()
	src.Docs[appctx.Key] = `{"version":1,"groups":[{"id":"x","name":"Project","enabled":true,"features":{"transcribe":true},"prompt":"Project names","urls":["example.com"]}]}`
	src.Docs[snippet.Key] = `{"snippets":[{"id":"s","trigger":"my signature","text":"My name"}]}`
	src.Terms = []transfer.TermRow{{Profile: "default", ID: "x", Term: "Refresh", Enabled: true}}
	doc, err := transfer.Export(src, transfer.Source{})
	if err != nil {
		t.Fatal(err)
	}
	file := filepath.Join(t.TempDir(), "sample.voxtsettings")
	if err := transfer.WriteFile(file, doc, nil); err != nil {
		t.Fatal(err)
	}
	a.manageTransfer(settingsTransferIntent{Op: "open"})
	a.importSettings(file, nil)
	if err := transfer.WriteFile(file, doc, []byte("changed-after-preview")); err != nil {
		t.Fatal(err)
	}
	a.manageTransfer(settingsTransferIntent{Op: "confirm"})
	if !a.transferUI.warning || len(a.aeRules.Groups) != 0 || len(a.dv.list) != 0 || len(a.snip.list.Snippets) != 0 {
		t.Fatal("applied a stale file preview", a.transferUI.status)
	}
	a.importSettings(file, []byte("changed-after-preview"))
	a.manageTransfer(settingsTransferIntent{Op: "confirm"})
	if len(a.aeRules.Groups) != 1 || len(a.aeBook.get().Groups) != 1 || len(a.dv.list) != 1 || len(a.snip.list.Snippets) != 1 {
		t.Fatal("missing live state", a.transferUI.status)
	}
	if a.aeRules.Groups[0].Prompt != "Project names" || a.snip.list.Snippets[0].Text != "My name" || a.dv.list[0].Term != "Refresh" {
		t.Fatal("wrong values")
	}
	// A pending UI edit must never be superseded by a stale review.
	h, err := transfer.History(a.transferPath())
	if err != nil || len(h) != 1 {
		t.Fatal(err, h)
	}
	a.manageTransfer(settingsTransferIntent{Op: "restore", Key: h[0].ID})
	a.setAppEnhancementGroupName(a.aeRules.Groups[0].ID, "Newer")
	a.manageTransfer(settingsTransferIntent{Op: "confirm"})
	if !a.transferUI.warning || a.aeRules.Groups[0].Name != "Newer" {
		t.Fatal("stale write", a.transferUI.status)
	}
}

type testTransferCredential struct{ value string }

func (s *testTransferCredential) Get() (string, error) { return s.value, nil }
func (s *testTransferCredential) Set(v string) error   { s.value = v; return nil }
func (s *testTransferCredential) Delete() error        { s.value = ""; return nil }

func TestSettingsTransferAuto(t *testing.T) {
	a, _, _ := newTestApp(t)
	oldSecret, oldDir := transferSecret, chooseDir
	key := &testTransferCredential{}
	transferSecret = func(id string) transferCredential { return key }
	dir := t.TempDir()
	chooseDir = func(_ *app, _, _ string, then func(string)) { then(dir) }
	t.Cleanup(func() { transferSecret = oldSecret; chooseDir = oldDir })
	cmd := func(op string) { a.manageTransfer(settingsTransferIntent{Op: op}) }
	cmd("open")
	cmd("folder")
	const pass = "secret-for-tests"
	a.manageTransfer(settingsTransferIntent{Op: "enable", Password: pass})
	if a.transferUI.draft == nil || !a.transferUI.draft.valid {
		t.Fatal(a.transferUI.status)
	}
	if files, _ := os.ReadDir(dir); len(files) != 0 {
		t.Fatal("published during preview")
	}
	cmd("confirm")
	if !a.transferUI.config.Enabled || key.value == "" {
		t.Fatal(a.transferUI.status)
	}
	v, err := json.Marshal(a.transferViewState())
	if err != nil || bytes.Contains(v, []byte(pass)) || bytes.Contains(v, []byte(key.value)) {
		t.Error("password leaked to view state")
	}
	a.stopTransferWatch()
	a.transferUI = transferController{}
	a.loadTransferPreferences()
	realDir, err := filepath.EvalSymlinks(dir)
	if err != nil {
		t.Fatal(err)
	}
	if string(a.transferUI.password) != pass || a.transferUI.config.Folder != realDir {
		t.Fatal("startup did not unlock", a.transferUI.status, len(a.transferUI.password), a.transferUI.config.Folder, dir)
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.Meeting.Prompt = "Only notes." })
	a.transferTick()
	b, _, _ := newTestApp(t)
	r, err := transfer.Sync(t.Context(), b.transferPath(), transfer.SyncRequest{Folder: dir, Mode: transfer.Receive, Password: []byte(pass), Apply: b.transferWriter()})
	if err != nil || !r.Changed || b.prefs.Features.Meeting.Prompt != "Only notes." {
		t.Fatal("sync failed", err, r.Changes)
	}
	cmd("stop")
	if a.transferUI.config.Enabled || key.value != "" || len(a.transferUI.password) != 0 || !strings.Contains(a.transferUI.status, "off") {
		t.Fatal("disable failed", a.transferUI.status)
	}
	if files, _ := os.ReadDir(dir); len(files) != 1 {
		t.Fatal("shared file was deleted or receiver wrote a file")
	}
}

type offlineCredential struct{}

func (offlineCredential) Set(string) error     { return errors.New("blocked test credential store") }
func (offlineCredential) Get() (string, error) { return "", errors.New("locked") }
func (offlineCredential) Delete() error        { return nil }

func TestSettingsTransferLockedStore(t *testing.T) {
	a, _, _ := newTestApp(t)
	prev := transferSecret
	transferSecret = func(string) transferCredential { return offlineCredential{} }
	t.Cleanup(func() { transferSecret = prev })
	folder := t.TempDir()
	a.transferUI.config = transfer.PreferencesFile{Folder: folder, Sections: []string{transfer.Prompts}, Mode: transfer.Both}
	a.manageTransfer(settingsTransferIntent{Op: "enable", Password: "fixture-passphrase"})
	if a.transferUI.draft == nil || !a.transferUI.draft.valid {
		t.Fatal("preview", a.transferUI.status)
	}
	a.manageTransfer(settingsTransferIntent{Op: "confirm"})
	if a.transferUI.config.Enabled || !a.transferUI.warning {
		t.Fatal("store failure left sync active")
	}
	files, err := os.ReadDir(folder)
	if err != nil || len(files) != 0 {
		t.Fatal("published before credential store passed", err)
	}
	cfg, err := transfer.LoadPreferences(a.transferPath())
	if err != nil || cfg.Enabled {
		t.Fatal("enabled on disk", err)
	}
}

func TestSettingsTransferStopsPendingOperation(t *testing.T) {
	a, _, _ := newTestApp(t)
	ctx, cancel := a.transferUI.operation()
	defer cancel()
	a.stopTransferWatch()
	if ctx.Err() == nil {
		t.Fatal("operation survived shutdown")
	}
}

func TestSettingsTransferBatchReview(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Rewrite.Prompt = "first on this device"
		s.Features.Meeting.Prompt = "second on this device"
	})
	before, err := transfer.Read(t.Context(), a.transferPath())
	if err != nil {
		t.Fatal(err)
	}
	src := before.Clone()
	s, err := settings.Migrate([]byte(src.Docs[settings.Key]))
	if err != nil {
		t.Fatal(err)
	}
	s.Features.Rewrite.Prompt = "first incoming"
	s.Features.Meeting.Prompt = "second incoming"
	raw, err := json.Marshal(s)
	if err != nil {
		t.Fatal(err)
	}
	src.Docs[settings.Key] = string(raw)
	for _, name := range []string{"A", "B", "C", "D", "E"} {
		src.Terms = append(src.Terms, transfer.TermRow{ID: name, Profile: "default", Term: "Term " + name, Enabled: true})
	}
	doc, err := transfer.Export(src, transfer.Source{})
	if err != nil {
		t.Fatal(err)
	}
	a.manageTransfer(settingsTransferIntent{Op: "open"})
	file := filepath.Join(t.TempDir(), "batch.voxtsettings")
	if err := transfer.WriteFile(file, doc, nil); err != nil {
		t.Fatal(err)
	}
	a.importSettings(file, nil)
	v := a.transferViewState()
	if !v.Bulk || !v.Next || v.CanApply || !v.Changes[0].Conflict || !v.Changes[1].Conflict {
		t.Fatal("conflicts did not come first")
	}
	a.manageTransfer(settingsTransferIntent{Op: "local", Key: "option/features.meeting.prompt"})
	a.manageTransfer(settingsTransferIntent{Op: "remote-all"})
	if v = a.transferViewState(); v.Bulk || !v.CanApply {
		t.Fatal(v.Summary)
	}
	a.manageTransfer(settingsTransferIntent{Op: "confirm"})
	if a.prefs.Features.Meeting.Prompt != "second on this device" || a.prefs.Features.Rewrite.Prompt != "first incoming" {
		t.Fatal("bulk choice overwrote an individual decision")
	}
	after, err := transfer.Read(t.Context(), a.transferPath())
	if err != nil || len(after.Terms) != 5 {
		t.Fatal(err, len(after.Terms))
	}
}

func TestSettingsTransferStorageInterlock(t *testing.T) {
	a, _, _ := newTestApp(t)
	oldOpen, oldRelaunch := chooseLibraryFile, appRelaunch
	restarts := 0
	appRelaunch = func() { restarts++ }
	t.Cleanup(func() { chooseLibraryFile, appRelaunch = oldOpen, oldRelaunch })
	dir := t.TempDir()
	a.transferUI.config.Folder = dir
	a.startMove(dir)
	if restarts != 0 || a.moving || len(a.toasts) == 0 || !strings.Contains(a.toasts[len(a.toasts)-1], "separate") {
		t.Fatal("moving the entire library to its sync folder was not blocked", a.toasts)
	}
	if files, err := os.ReadDir(dir); err != nil || len(files) != 0 {
		t.Fatal("private file in sync folder", files, err)
	}
	file := filepath.Join(t.TempDir(), "full.voxtlibrary")
	chooseLibraryFile = func(_ *app, then func(string)) { then(file) }
	a.transferUI.busy = true
	a.eraseAll()
	a.startMove(t.TempDir())
	a.importLibrary()
	if restarts != 0 || a.erasing || a.moving || !a.transferUI.busy || !strings.Contains(a.toasts[len(a.toasts)-1], "in progress") {
		t.Fatal("locked storage changed", a.toasts)
	}
	a.transferUI.busy = false
	a.importLibrary() // missing file must release the interlock
	if restarts != 0 || a.transferUI.busy {
		t.Fatal("failed import left settings busy")
	}
}

func TestSettingsTransferChineseReview(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 720)
	oldSave, oldOpen := chooseExportFile, chooseSettingsFile
	file := filepath.Join(t.TempDir(), "Voxt.voxtsettings")
	chooseExportFile = func(_ *app, _, _ string, then func(string)) { then(file) }
	chooseSettingsFile = func(_ *app, then func(string)) { then(file) }
	t.Cleanup(func() { chooseExportFile, chooseSettingsFile = oldSave, oldOpen })
	a.updateSettings(func(s *settings.Settings) {
		s.General.Language = "zh-Hans"
		s.Features.Rewrite.Prompt = "保留产品名称和英文缩写。"
	})
	a.applyLocale()
	a.navigate("/settings/storage")
	frames(tt)
	transferFrame(t, tt, "storage-zh")
	click(t, tt, "管理同步…")
	frames(tt)
	transferFrame(t, tt, "default-zh")
	click(t, tt, "导出配置…")
	a.updateSettings(func(s *settings.Settings) { s.Features.Rewrite.Prompt = "改写时保留原文段落。" })
	click(t, tt, "导入配置…")
	if !has(tt, "使用传入版本") || !has(tt, "保留本机") {
		t.Fatal("conflict not visible", a.transferUI.status)
	}
	transferFrame(t, tt, "conflict-zh")
	click(t, tt, "使用传入版本")
	scrollSettingsToText(tt, "应用设置")
	click(t, tt, "应用设置")
	if a.prefs.Features.Rewrite.Prompt != "保留产品名称和英文缩写。" {
		t.Fatal("apply", a.transferUI.status)
	}
	scrollSettingsToText(tt, "版本历史")
	click(t, tt, "版本历史")
	scrollSettingsToText(tt, "预览恢复")
	click(t, tt, "预览恢复")
	frames(tt)
	transferFrame(t, tt, "restore-zh")
	scrollSettingsToText(tt, "恢复此版本")
	click(t, tt, "恢复此版本")
	if a.prefs.Features.Rewrite.Prompt != "改写时保留原文段落。" {
		t.Fatal("restore", a.transferUI.status)
	}
}

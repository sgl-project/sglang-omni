package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
	"github.com/sgl-project/sglang-omni/Voxt/internal/transfer"
)

func TestSettingsTransferReview(t *testing.T) {
	a, _, _ := newTestApp(t)
	file := filepath.Join(t.TempDir(), "Voxt.voxtsettings")
	oldSave, oldOpen := chooseExportFile, chooseSettingsFile
	chooseExportFile = func(_ *app, _, _ string, then func(string)) { then(file) }
	chooseSettingsFile = func(_ *app, then func(string)) { then(file) }
	t.Cleanup(func() { chooseExportFile, chooseSettingsFile = oldSave, oldOpen })
	a.updateSettings(func(s *settings.Settings) { s.Features.Rewrite.Prompt = "Keep technical terms." })
	a.navigate("/settings/storage")
	a.manageTransfer(settingsTransferIntent{Op: "open"})
	if s := a.transferViewState(); s == nil || !s.Expanded || len(s.Sections) == 0 {
		t.Fatal("empty selection")
	}
	a.manageTransfer(settingsTransferIntent{Op: "toggle", Key: transfer.Shortcuts})
	if !slices.Contains(a.transferUI.config.Sections, transfer.Shortcuts) {
		t.Fatal("shortcut option was not selected", a.transferUI.config.Sections)
	}
	a.manageTransfer(settingsTransferIntent{Op: "export"})
	if _, err := os.Stat(file); !os.IsNotExist(err) || !a.transferUI.warning {
		t.Fatal("export without a password must stop before writing")
	}
	const testPass = "synthetic-UI-password"
	a.manageTransfer(settingsTransferIntent{Op: "export", Password: testPass})
	data, err := os.ReadFile(file)
	if err != nil || bytes.Contains(data, []byte("Keep technical terms.")) || bytes.Contains(data, []byte("shortcuts")) {
		t.Fatal("export must be encrypted", err, a.transferUI.status)
	}
	doc, err := transfer.Decode(data, []byte(testPass))
	if err != nil || !slices.Contains(doc.Sections, transfer.Shortcuts) {
		t.Fatal("missing shortcuts in encrypted export", err)
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.Rewrite.Prompt = "Local text." })
	a.manageTransfer(settingsTransferIntent{Op: "import", Password: testPass})
	if !a.transferViewState().Review || a.transferUI.draft == nil || a.transferUI.draft.valid {
		t.Fatal("missing conflict review", a.transferUI.status)
	}
	if a.prefs.Features.Rewrite.Prompt != "Local text." {
		t.Fatal("preview wrote preferences")
	}

	a.manageTransfer(settingsTransferIntent{Op: "remote", Key: "option/features.rewrite.prompt"})
	if !a.transferUI.draft.valid {
		t.Fatal("unresolved after choice")
	}
	a.manageTransfer(settingsTransferIntent{Op: "confirm"})
	if a.prefs.Features.Rewrite.Prompt != "Keep technical terms." || a.lib.settings.Get().Features.Rewrite.Prompt != a.prefs.Features.Rewrite.Prompt {
		t.Fatalf("stale preference %q %q", a.prefs.Features.Rewrite.Prompt, a.transferUI.status)
	}

	a.manageTransfer(settingsTransferIntent{Op: "history"})
	if len(a.transferUI.history) != 1 {
		t.Fatal(a.transferUI.status)
	}

	a.manageTransfer(settingsTransferIntent{Op: "restore", Key: a.transferUI.history[0].ID})
	if a.transferUI.draft == nil {
		t.Fatal("review did not open", a.transferUI.status)
	}
	review := a.transferViewState()
	if len(review.History) != 1 || !strings.Contains(review.Source, review.History[0].Title) || strings.Contains(review.Source, ".undo") {
		t.Fatal("review must identify the selected restore point by local time")
	}

	a.manageTransfer(settingsTransferIntent{Op: "confirm"})
	if a.prefs.Features.Rewrite.Prompt != "Local text." {
		t.Fatal("undo failed", a.transferUI.status, a.transferUI.draft != nil, a.transferUI.busy, a.settingsOpen)
	}
	a.updateSettings(func(s *settings.Settings) { s.General.Language = "zh-Hans" })
	a.applyLocale()
	state := a.transferViewState()
	if state == nil || !slices.ContainsFunc(state.Sections, func(s transferToggleView) bool { return s.Title == "个人词典" }) {
		t.Fatal("the selection did not refresh after a language change")
	}
}

func TestSettingsTransferExplicitUnencryptedImport(t *testing.T) {
	a, _, _ := newTestApp(t)
	file := filepath.Join(t.TempDir(), "legacy.voxtsettings")
	oldOpen := chooseSettingsFile
	chooseSettingsFile = func(_ *app, then func(string)) { then(file) }
	t.Cleanup(func() { chooseSettingsFile = oldOpen })
	a.updateSettings(func(s *settings.Settings) { s.Features.Rewrite.Prompt = "from a legacy file" })
	src, err := transfer.Read(t.Context(), a.transferPath())
	if err != nil {
		t.Fatal(err)
	}
	doc, err := transfer.Export(src, transfer.Source{Sections: []string{transfer.Prompts}})
	if err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(file, data, 0600); err != nil {
		t.Fatal(err)
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.Rewrite.Prompt = "keep locally" })
	a.navigate("/settings/storage")
	a.manageTransfer(settingsTransferIntent{Op: "open"})
	a.manageTransfer(settingsTransferIntent{Op: "import", Password: "synthetic-passphrase"})
	if a.transferUI.draft != nil || !a.transferUI.warning {
		t.Fatal("accepted a readable file where encrypted input was required")
	}

	a.manageTransfer(settingsTransferIntent{Op: "import-unencrypted"})
	if a.transferUI.draft == nil || !strings.Contains(a.transferViewState().Source, "Unencrypted file") {
		t.Fatal("missing explicit warning in preview", a.transferUI.status)
	}
	a.manageTransfer(settingsTransferIntent{Op: "cancel"})
	if a.prefs.Features.Rewrite.Prompt != "keep locally" || a.transferUI.draft != nil {
		t.Fatal("cancelled preview affected settings")
	}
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
	if err := transfer.WriteFile(file, doc, []byte("test-file-password")); err != nil {
		t.Fatal(err)
	}
	a.manageTransfer(settingsTransferIntent{Op: "open"})
	a.importSettings(file, []byte("test-file-password"), false)
	if err := transfer.WriteFile(file, doc, []byte("changed-after-preview")); err != nil {
		t.Fatal(err)
	}
	a.manageTransfer(settingsTransferIntent{Op: "confirm"})
	if !a.transferUI.warning || len(a.aeRules.Groups) != 0 || len(a.dv.list) != 0 || len(a.snip.list.Snippets) != 0 {
		t.Fatal("applied a stale file preview", a.transferUI.status)
	}
	a.importSettings(file, []byte("changed-after-preview"), false)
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
	if err := transfer.WriteFile(file, doc, []byte("test-file-password")); err != nil {
		t.Fatal(err)
	}
	a.importSettings(file, []byte("test-file-password"), false)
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
	a.importLibrary(false)
	if restarts != 0 || a.erasing || a.moving || !a.transferUI.busy || !strings.Contains(a.toasts[len(a.toasts)-1], "in progress") {
		t.Fatal("locked storage changed", a.toasts)
	}
	a.transferUI.busy = false
	a.importLibrary(false) // missing file must release the interlock
	if restarts != 0 || a.transferUI.busy {
		t.Fatal("failed import left settings busy")
	}
}

func TestSettingsTransferInstalledSpeech(t *testing.T) {
	a, _, _ := newTestApp(t)
	for _, id := range []string{models.ASRQwen6bit, models.ASRFast, models.ASRXASR, models.ASRMoss, "remote-service"} {
		a.local = &featureCacheLocal{fakeLocal: readyLocal(), alternate: local.Model{Kind: local.ASR, ID: id, Features: []string{"meeting"}}}
		available := a.transferOptions().Available
		if got := available["meeting/asr."+id]; got != id {
			t.Errorf("installed %s mapped to %q", id, got)
		}
		if got := available["rewrite/asr."+id]; got == id {
			t.Errorf("meeting-only %s offered for Rewrite", id)
		}
	}
}

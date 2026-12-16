package main

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/transfer"
)

// Exercise UI actions with three disposable libraries. The release check
// can also run each step on a different OS, carrying just the two encrypted
// files across. File pickers return the fixture path without native dialogs.
func TestSettingsTransferClientExchange(t *testing.T) {
	dir := t.TempDir()
	roles := []string{"mac-send", "win-return", "mac-verify"}
	split := os.Getenv("VOXT_SYNC_UI_ROLE")
	if split != "" {
		dir = os.Getenv("VOXT_SYNC_UI_SAMPLE")
		if !filepath.IsAbs(dir) || !slices.Contains(roles, split) {
			t.Fatal("invalid exchange fixture or role")
		}
		roles = []string{split}
	}
	const pw = "synthetic-ui-secret-123"
	const first = "Mac 提示词 · 保留名称"
	const second = "Windows 提示词 · 保留名称"
	for _, role := range roles {
		t.Run(role, func(t *testing.T) {
			a, _, tt := newTestApp(t)
			tt.SetSize(windowWidth, 720)
			folder := dir
			var file string
			prevSave, prevOpen := chooseExportFile, chooseSettingsFile
			chooseExportFile = func(_ *app, _, _ string, then func(string)) { then(file) }
			chooseSettingsFile = func(_ *app, then func(string)) { then(file) }
			t.Cleanup(func() { chooseExportFile, chooseSettingsFile = prevSave, prevOpen })
			mic := "local-" + role
			setPrompt := func(text string) {
				a.updateSettings(func(s *settings.Settings) {
					s.Features.Rewrite.Prompt = text
					s.Audio.Devices = []string{mic}
				})
			}
			original := "Original " + role
			setPrompt(original)
			a.navigate("/settings/storage")
			click(t, tt, "Manage sync…")
			if role != "mac-send" {
				file = filepath.Join(folder, "ui-mac.voxtsettings")
				expect := first
				count := 1
				if role == "mac-verify" {
					file = filepath.Join(folder, "ui-windows.voxtsettings")
					expect = second
					count = 2
				}
				a.storageState.transferPassword = pw
				click(t, tt, "Import settings…")
				if a.transferUI.draft == nil || a.transferUI.draft.valid || !has(tt, "Use incoming") || a.prefs.Features.Rewrite.Prompt != original {
					t.Fatal("missing conflict preview", a.transferUI.status)
				}
				if split != "" {
					source := "macos"
					if role == "mac-verify" {
						source = "windows"
					}
					if a.transferUI.draft.document.SourcePlatform != source {
						t.Fatal("wrong platform marker")
					}
				}
				click(t, tt, "Use incoming")
				scrollSettingsToText(tt, "Apply settings")
				click(t, tt, "Apply settings")
				if a.prefs.Features.Rewrite.Prompt != expect || !slices.Equal(a.prefs.Audio.Devices, []string{mic}) || len(a.dv.list) != count {
					t.Fatal("settings or refresh mismatch", a.transferUI.status, len(a.dv.list))
				}
				data, err := transfer.Read(t.Context(), a.transferPath())
				if err != nil || len(data.Terms) != count || len(data.Terms[0].Aliases) == 0 {
					t.Fatal("persisted terms", err)
				}
			}
			if role != "mac-verify" {
				text := first
				file = filepath.Join(folder, "ui-mac.voxtsettings")
				if role == "win-return" {
					text = second
					file = filepath.Join(folder, "ui-windows.voxtsettings")
				}
				if _, e := os.Lstat(file); !os.IsNotExist(e) {
					t.Fatal("choose an empty test destination")
				}
				setPrompt(text)
				if err := a.lib.store.Dictionary().Put(t.Context(), store.Term{ID: "same-" + role, Term: "Voxt " + role, Aliases: []string{"voice " + role}, Note: "shared", Enabled: true, CreatedAt: time.Now()}); err != nil {
					t.Fatal(err)
				}
				a.storageState.transferPassword = pw
				scrollSettingsToText(tt, "Export settings…")
				click(t, tt, "Export settings…")
				sealed, err := os.ReadFile(file)
				if err != nil || !bytes.HasPrefix(sealed, []byte("VOXT-SEALED-1")) || bytes.Contains(sealed, []byte(text)) || a.storageState.transferPassword != "" {
					t.Fatal("unsafe UI export", err, a.transferUI.status)
				}
			}
			if role != "mac-send" {
				h, err := transfer.History(a.transferPath())
				if err != nil || len(h) != 1 {
					t.Fatal("missing restore point", err)
				}
				a.manageTransfer(settingsTransferIntent{Op: "restore", Key: h[0].ID})
				if a.transferUI.draft == nil || a.transferUI.draft.plan.Count(transfer.Remove) == 0 {
					t.Fatal("missing removal preview")
				}
				a.manageTransfer(settingsTransferIntent{Op: "confirm"})
				if a.prefs.Features.Rewrite.Prompt != original || len(a.dv.list) != 0 || !slices.Equal(a.prefs.Audio.Devices, []string{mic}) {
					t.Fatal("failed to restore", a.transferUI.status)
				}
			}
		})
	}
}

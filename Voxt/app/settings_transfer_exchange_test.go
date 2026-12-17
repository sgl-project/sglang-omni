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

// Exercise Storage actions with three disposable libraries. The release check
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
			a, _, _ := newTestApp(t)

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
			a.manageTransfer(settingsTransferIntent{Op: "open"})
			if role != "mac-send" {
				file = filepath.Join(folder, "ui-mac.voxtsettings")
				expect := first
				count := 1
				if role == "mac-verify" {
					file = filepath.Join(folder, "ui-windows.voxtsettings")
					expect = second
					count = 2
				}

				a.manageTransfer(settingsTransferIntent{Op: "import", Password: pw})
				if a.transferUI.draft == nil || a.transferUI.draft.valid || !a.transferViewState().Review || a.prefs.Features.Rewrite.Prompt != original {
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
				a.manageTransfer(settingsTransferIntent{Op: "remote-all"})

				a.manageTransfer(settingsTransferIntent{Op: "confirm"})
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

				a.manageTransfer(settingsTransferIntent{Op: "export", Password: pw})
				sealed, err := os.ReadFile(file)
				if err != nil || !bytes.HasPrefix(sealed, []byte("VOXT-SEALED-1")) || bytes.Contains(sealed, []byte(text)) {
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
				want, terms := original, 0
				if role == "win-return" {
					// Both the reply and the additional term were created
					// after receiving the first file and must survive undo.
					want, terms = second, 1
					if len(a.dv.list) != 1 || a.dv.list[0].Term != "Voxt win-return" {
						t.Fatal("undo removed a later dictionary entry")
					}
				}
				if a.prefs.Features.Rewrite.Prompt != want || len(a.dv.list) != terms || !slices.Equal(a.prefs.Audio.Devices, []string{mic}) {
					t.Fatal("failed to restore", a.transferUI.status)
				}
			}
		})
	}
}

package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/transfer"
)

func TestStorageHasOneSimpleLibraryExportEntry(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/storage")
	frames(tt)
	for _, unwanted := range []string{"Settings for another computer", "Transfer password", "Export settings…", "Encrypted folder sync"} {
		if has(tt, unwanted) {
			t.Fatalf("the storage page still offers a second transfer flow: %q", unwanted)
		}
	}

	var suggested string
	oldSave := chooseExportFile
	chooseExportFile = func(_ *app, _, name string, _ func(string)) { suggested = name }
	t.Cleanup(func() { chooseExportFile = oldSave })
	clickControl(t, tt, "Library")
	frames(tt)
	click(t, tt, "Export…")
	click(t, tt, "Choose location…")
	if filepath.Ext(suggested) != ".voxtlibrary" {
		t.Fatalf("export suggested %q, want a .voxtlibrary file", suggested)
	}
	for _, unwanted := range []string{"Transfer password", "Export settings…", ".voxtsettings"} {
		if has(tt, unwanted) {
			t.Fatalf("the export flow contains %q", unwanted)
		}
	}
}

func TestStorageLibraryImportAcceptsLegacySettings(t *testing.T) {
	const pass = "synthetic-legacy-file-password"
	for _, encrypted := range []bool{true, false} {
		t.Run(map[bool]string{true: "encrypted", false: "unencrypted"}[encrypted], func(t *testing.T) {
			source, _, _ := newTestApp(t)
			source.updateSettings(func(s *settings.Settings) { s.Features.Rewrite.Prompt = "from the old settings file" })
			source.manageTransfer(settingsTransferIntent{Op: "open"})
			src, err := transfer.Read(t.Context(), source.transferPath())
			if err != nil {
				t.Fatal(err)
			}
			doc, err := transfer.Export(src, transfer.Source{Sections: []string{transfer.Prompts}})
			if err != nil {
				t.Fatal(err)
			}
			file := filepath.Join(t.TempDir(), "old.voxtsettings")
			if encrypted {
				if err := transfer.WriteFile(file, doc, []byte(pass)); err != nil {
					t.Fatal(err)
				}
			} else {
				raw, err := json.Marshal(doc)
				if err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(file, raw, 0600); err != nil {
					t.Fatal(err)
				}
			}

			target, _, _ := newTestApp(t)
			target.updateSettings(func(s *settings.Settings) { s.Features.Rewrite.Prompt = "keep the local prompt" })
			oldOpen := chooseLibraryFile
			chooseLibraryFile = func(_ *app, then func(string)) { then(file) }
			t.Cleanup(func() { chooseLibraryFile = oldOpen })
			target.navigate("/settings/storage")
			target.importLibrary(false)
			if !target.transferUI.expanded {
				t.Fatalf("the legacy file did not open an import flow: %q", target.toasts)
			}
			if encrypted {
				if target.transferUI.draft != nil {
					t.Fatal("an encrypted file was imported without its password")
				}
				target.manageTransfer(settingsTransferIntent{Op: "import", Password: pass})
			}
			if target.transferUI.draft == nil {
				t.Fatalf("no review for the old settings file: %q", target.transferUI.status)
			}
			if target.prefs.Features.Rewrite.Prompt != "keep the local prompt" {
				t.Fatal("the preview changed local settings")
			}
			target.manageTransfer(settingsTransferIntent{Op: "remote", Key: "option/features.rewrite.prompt"})
			target.manageTransfer(settingsTransferIntent{Op: "confirm"})
			if target.prefs.Features.Rewrite.Prompt != "from the old settings file" {
				t.Fatalf("the legacy import did not apply: %q", target.transferUI.status)
			}
			if strings.Contains(strings.Join(target.toasts, " "), pass) {
				t.Fatal("the file password reached a toast")
			}
		})
	}
}

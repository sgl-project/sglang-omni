package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestStorageLibraryExportNotice(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400)
	a.navigate("/settings/storage")
	clickControl(t, tt, "Export library")
	if !has(tt, "The file includes your history and meetings. It is not encrypted.") || !has(tt, "Choose location…") {
		t.Fatal("show the unencrypted library notice before the file picker opens")
	}
	a.updateSettings(func(s *settings.Settings) { s.General.Language = "zh-Hans" })
	a.applyLocale()
	if !has(tt, "导出文件包含历史和会议记录，文件未经加密") || !has(tt, "选择保存位置…") {
		t.Fatal("missing Chinese library notice or export action")
	}
}

// TestStorageShowsItsButtonsAtOnce: a page just opened has every button to press, none
// behind a row to open and none that ends in dots, and says that the models are shared.
func TestStorageShowsItsButtonsAtOnce(t *testing.T) {
	for _, button := range []string{"Import library", "Export library", "Move", "Change", "Clear history", "Reset Voxt"} {
		host, err := loadMeetingDemoHost("testdata/meeting")
		if err != nil {
			t.Fatal(err)
		}
		selectMeetingDemoFixture(t, host, "en/settings-storage-normal")
		tt := newMeetingDemoTester(t, host)
		tt.SetSize(windowWidth, 2400)
		for _, text := range tt.Texts() {
			if text == button+"…" || text == "Import…" || text == "Export…" {
				t.Errorf("%q ends in dots", text)
			}
		}
		if note, ok := tt.Find("Shared by all apps that use this model library"); !ok || note.W < 100 { // the mark of a tooltip has the same label
			t.Error("the page does not say that other apps use the models")
		}
		clickControl(t, tt, button)
	}
}

// TestStorageSearchFindsTheSharedLibrary: a search finds the model library by the note
// that other apps use it, on the page itself.
func TestStorageSearchFindsTheSharedLibrary(t *testing.T) {
	host, err := loadMeetingDemoHost("testdata/meeting")
	if err != nil {
		t.Fatal(err)
	}
	selectMeetingDemoFixture(t, host, "en/settings-storage-normal")
	host.settingsForm.search = "shared by all apps"
	tt := newMeetingDemoTester(t, host)
	if !hasExact(tt, "Model library") || hasExact(tt, "Data folder") {
		t.Errorf("found %q", tt.Texts())
	}
}

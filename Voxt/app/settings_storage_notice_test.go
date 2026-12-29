package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestStorageLibraryExportNotice(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400)
	a.navigate("/settings/storage")
	clickControl(t, tt, "Library")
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

package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestStorageLibraryExportNotice(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/storage")
	if !has(tt, "This file contains unencrypted history and meetings. Keep it private.") || !has(tt, "Export…") {
		t.Fatal("show the unencrypted library notice before the file picker opens")
	}
	a.updateSettings(func(s *settings.Settings) { s.General.Language = "zh-Hans" })
	a.applyLocale()
	if !has(tt, "此文件包含未加密的历史记录和会议内容，请妥善保管。") || !has(tt, "导出…") {
		t.Fatal("missing Chinese library notice or export action")
	}
}

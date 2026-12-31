package i18n

import (
	"strings"
	"testing"
)

func TestVocodeUpdateUsesTheFeatureName(t *testing.T) {
	translator := NewTranslator("zh-Hans")
	got := translator.T("Update DeepSeek Harness to %s to use tasks.", "0.4.0-rc.1")
	if !strings.Contains(got, "Vocode") || strings.Contains(got, "任务功能") {
		t.Errorf("update notice = %q, want Vocode rather than 任务功能", got)
	}
	if got := translator.T("New task"); got != "新建任务" {
		t.Errorf("single-task wording = %q, want 新建任务", got)
	}
}

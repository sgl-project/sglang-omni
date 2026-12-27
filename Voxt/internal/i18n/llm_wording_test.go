package i18n

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestSimplifiedChineseUsesLLMServiceWording(t *testing.T) {
	entries, err := os.ReadDir("locales/zh-Hans")
	if err != nil {
		t.Fatal(err)
	}
	for _, entry := range entries {
		if entry.IsDir() || filepath.Ext(entry.Name()) != ".json" {
			continue
		}
		data, err := os.ReadFile(filepath.Join("locales/zh-Hans", entry.Name()))
		if err != nil {
			t.Fatal(err)
		}
		for _, legacy := range []string{"AI 服务", "AI 模型"} {
			if strings.Contains(string(data), legacy) {
				t.Errorf("%s still contains %q; use LLM wording", entry.Name(), legacy)
			}
		}
	}
}

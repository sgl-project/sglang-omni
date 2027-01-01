package main

import (
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func newBackupModelsTestApp(t *testing.T) (*app, *ui.Tester) {
	a, _, tt := newTestApp(t)
	a.local = readyLocal()
	a.updateSettings(func(s *settings.Settings) {
		providers.Put(s, settings.Provider{ID: "custom", Endpoint: "http://localhost:9001/v1", Model: "test-model-a"})
		providers.Put(s, settings.Provider{ID: "custom-2", Endpoint: "http://localhost:9002/v1", Model: "test-model-b"})
	})
	a.keyMasks[providers.Account(local.LLM, "custom")] = "masked"
	a.keyMasks[providers.Account(local.LLM, "custom-2")] = "masked"
	a.checkModels()
	return a, tt
}

func TestBackupModelsWording(t *testing.T) {
	previous := i18n.Locale()
	t.Cleanup(func() { i18n.SetLocale(previous) })
	i18n.SetLocale("en")
	a, tt := newBackupModelsTestApp(t)
	a.navigate(modelsPath)
	frames(tt)
	if !has(tt, "Backup models") {
		t.Fatalf("Backup models title missing: %q", tt.Texts())
	}
	if has(tt, "Try the next model when one fails, in your order. Each model receives the same text.") {
		t.Fatalf("Backup models has a redundant explanatory caption: %q", tt.Texts())
	}
	if has(tt, "Backup services") {
		t.Fatalf("old Backup services wording is still shown: %q", tt.Texts())
	}
	i18n.SetLocale("zh-Hans")
	a.navigate(modelsPath)
	frames(tt)
	if !has(tt, "备用模型") {
		t.Fatalf("Chinese Backup models title missing: %q", tt.Texts())
	}
	if has(tt, "出错时按顺序改用下一个模型，每个模型都会收到相同的文字") {
		t.Fatalf("Chinese Backup models has a redundant explanatory caption: %q", tt.Texts())
	}
	if has(tt, "备用服务") {
		t.Fatalf("old Chinese Backup services wording is still shown: %q", tt.Texts())
	}
}

// TestBackupModelsTip: the ⓘ after the title says what the backup models are for.
// A click on it opens the words and not the list.
func TestBackupModelsTip(t *testing.T) {
	previous := i18n.Locale()
	t.Cleanup(func() { i18n.SetLocale(previous) })
	a, tt := newBackupModelsTestApp(t)
	i18n.SetLocale("zh-Hans")
	tt.SetSize(windowWidth, 1700)
	a.navigate(modelsPath)
	frames(tt)
	const words = "某个功能选的语言模型出错或打不开时，Voxt 按这里的顺序改问下一个，把这次的事做完。用于转录、翻译和改写，不用于会议和 SGLive。备用模型会收到同样的内容。ChatGPT 额度用完时不会自动换"
	tip, ok := tt.Find(words)
	if !ok {
		t.Fatal("no ⓘ")
	}
	const list = "Qwen3.5 4B OptiQ (4bit)" // the first model of the order
	tt.ClickAt(tip.X+tip.W/2, tip.Y+tip.H/2)
	frames(tt)
	if !tt.HasText(words) || has(tt, list) {
		t.Fatalf("after a click on the ⓘ: words %v, list %v", tt.HasText(words), has(tt, list))
	}
	tt.Key(0, ui.KeyEscape)
	frames(tt)
	click(t, tt, "备用模型")
	if !has(tt, list) {
		t.Fatalf("a click on the row does not open the list: %q", tt.Texts())
	}
}

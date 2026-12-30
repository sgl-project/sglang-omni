package i18n

import (
	"encoding/json"
	"io/fs"
	"path"
	"strings"
	"testing"
)

var colloquialChineseWords = []string{
	"问我", "帮我", "我的", "哦", "啦", "搞定", "一下下", "嘛", "呢", "吧", "哈哈",
	"试一试", "马上", "起名", "没人", "跟不上", "太长了", "它想", "选一个",
}

// This SGLive permission setting is covered by the separate SGLive copy pass.
var sgliveOwnedChineseKeys = map[string]bool{
	"Ask only about money and permanent deletion": true,
}

// These strings are user-facing examples, not instructions in the UI.
var userAuthoredChinese = map[string]bool{
	"My Voxt!":          true,
	"my office address": true,
	"my work email":     true,
	"my meeting link":   true,
	"Let's go camping in the mountains this weekend; remember to bring a warm jacket and a torch.": true,
}

func TestSimplifiedChineseCopyIsFormal(t *testing.T) {
	files, err := fs.Glob(localeFS, "locales/zh-Hans/*.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, file := range files {
		// SGLive settings, overlay text and prompts have a separate owner.
		if path.Base(file) == "sglive.json" {
			continue
		}
		data, err := localeFS.ReadFile(file)
		if err != nil {
			t.Fatal(err)
		}
		var messages map[string]string
		if err := json.Unmarshal(data, &messages); err != nil {
			t.Fatal(err)
		}
		for key, value := range messages {
			if sgliveOwnedChineseKeys[key] || strings.Contains(key, "SGLive") || strings.Contains(value, "SGLive") || userAuthoredChinese[key] {
				continue
			}
			for _, word := range colloquialChineseWords {
				if strings.Contains(value, word) {
					t.Errorf("%s: %q contains colloquial UI wording %q: %q", file, key, word, value)
				}
			}
		}
	}
}

func TestSimplifiedChineseUsesSpeechModelTerm(t *testing.T) {
	for key, value := range readLocale(t, "zh-Hans") {
		if strings.Contains(value, "语音模型") {
			t.Errorf("%q uses 语音模型; the product term is 语音识别模型: %q", key, value)
		}
	}
}

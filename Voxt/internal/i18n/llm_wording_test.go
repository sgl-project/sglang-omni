package i18n

import (
	"os"
	"path/filepath"
	"regexp"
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
		for _, legacy := range []string{"AI 服务", "AI 服务整理", "AI 模型", "AI 整理"} {
			if strings.Contains(string(data), legacy) {
				t.Errorf("%s still contains %q; use LLM wording", entry.Name(), legacy)
			}
		}
	}
}

// Apple's frameworks and Zhipu's service are third-party product names. Their
// AI is allowed; a standalone AI anywhere else refers to the language model.
var llmAIWord = regexp.MustCompile(`\bApple Core AI\b|\bCore AI\b|\bZhipu AI\b|智谱 AI|\bAI\b`)

func hasGenericAI(text string) bool {
	for _, word := range llmAIWord.FindAllString(text, -1) {
		if word == "AI" {
			return true
		}
	}
	return false
}

func TestLLMWordingHasNoGenericAI(t *testing.T) {
	check := func(where, text string) {
		if hasGenericAI(text) {
			t.Errorf("%s contains generic AI wording; use LLM: %q", where, text)
		}
	}
	keys, _, _ := sourceKeys(t)
	for key := range keys {
		check("English source", key)
	}
	for _, tag := range Supported() {
		for key, translation := range readLocale(t, tag) {
			check(tag+" source", key)
			check(tag+" translation", translation)
		}
	}

	for _, allowed := range []string{"Apple Core AI", "Core AI", "Zhipu AI", "智谱 AI"} {
		if hasGenericAI(allowed) {
			t.Errorf("third-party product name %q was not allowed", allowed)
		}
	}
	if !hasGenericAI("AI polish") {
		t.Error("the wording check does not detect generic AI")
	}
}

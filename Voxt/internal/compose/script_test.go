package compose

import (
	"io/fs"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/lang"
)

// TestTraditionalSet: the Traditional set has every template of the
// Simplified one, with the same variables, and no Simplified character.
func TestTraditionalSet(t *testing.T) {
	names, err := fs.Glob(templates, "templates/zh-Hans/*.txt")
	if err != nil || len(names) == 0 {
		t.Fatal(names, err)
	}
	traditional, _ := fs.Glob(templates, "templates/zh-Hant/*.txt")
	if len(traditional) != len(names) {
		t.Errorf("%d templates, want %d", len(traditional), len(names))
	}
	variable := regexp.MustCompile(`\{\{[A-Z_]+\}\}`)
	variables := func(text string) []string {
		list := variable.FindAllString(strings.ReplaceAll(text, "{{SCRIPT}}", ""), -1)
		slices.Sort(list)
		return slices.Compact(list)
	}
	for _, path := range names {
		name := strings.TrimSuffix(path[strings.LastIndex(path, "/")+1:], ".txt")
		simplified, text := template(Chinese, name), template(TraditionalChinese, name)
		if !lang.InChineseScript(text, "zh-Hant") {
			t.Errorf("%s has Simplified characters:\n%s", name, text)
		}
		if got, want := variables(text), variables(simplified); !slices.Equal(got, want) {
			t.Errorf("%s: variables %q, want %q", name, got, want)
		}
	}
}

// TestPromptScript: each script has its own rules, which name it. They stay
// as they were when nothing says a script, and for Cantonese.
func TestPromptScript(t *testing.T) {
	build := func(in Input) string {
		t.Helper()
		out, err := Build(in)
		if err != nil {
			t.Fatal(err)
		}
		return out.System
	}
	dictation := Input{Task: Transcribe, Cleanup: true, Structure: true, Text: "嗯发给王老师", OtherLanguages: []string{"en"}}
	for _, c := range []struct{ main, rule, rewrite string }{
		{"zh-Hant", "中文一律寫成繁體中文", "中文預設寫成台灣的繁體中文"},
		{"zh-TW", "中文一律寫成繁體中文", "中文預設寫成台灣的繁體中文"},
		{"zh-Hans", "中文一律写成简体中文", "中文默认写成简体中文"},
	} {
		in := dictation
		in.MainLanguage = c.main
		for want, system := range map[string]string{
			c.rule:    build(in),
			c.rewrite: build(Input{Task: Rewrite, MainLanguage: c.main, Instruction: "寫信"}),
		} {
			if !strings.Contains(system, want) || strings.Contains(system, "{{") || !lang.InChineseScript(system, lang.MandarinScript(c.main)) {
				t.Errorf("%s, want %q and one script:\n%s", c.main, want, system)
			}
		}
	}
	// Taiwan's words are only for the user's own speech in Traditional.
	for main, want := range map[string]bool{"zh-Hant": true, "zh-Hans": false} {
		in := dictation
		in.MainLanguage = main
		if got := strings.Contains(build(in), "「視頻」寫成「影片」"); got != want {
			t.Errorf("%s: Taiwan's words %v, want %v", main, got, want)
		}
	}
	for _, main := range []string{"zh", "yue", "yue-Hant"} {
		in := dictation
		in.MainLanguage = main
		if system := build(in); strings.Contains(system, "一律写成") || !strings.Contains(system, "基础清理") {
			t.Errorf("%s:\n%s", main, system)
		}
	}
}

// TestEditedPromptScript: a built-in prompt the user edited in one script
// gets no second clean-up and example when the other is chosen.
func TestEditedPromptScript(t *testing.T) {
	in := Input{Task: Transcribe, Cleanup: true, MainLanguage: "zh-Hans", Text: "x"}
	edited, err := Build(in)
	if err != nil {
		t.Fatal(err)
	}
	in.MainLanguage, in.TaskPrompt = "zh-Hant", edited.System
	out, err := Build(in)
	if err != nil || slices.Contains(out.Layers, "cleanup") || slices.Contains(out.Layers, "example") {
		t.Errorf("%v, layers %q", err, out.Layers)
	}
}

// TestTranslateScript: a translation into Chinese is in the target's
// script, else in the user's.
func TestTranslateScript(t *testing.T) {
	for _, c := range []struct{ target, main, want string }{
		{"zh", "zh-Hant", "翻譯成繁體中文"},
		{"zh-Hans", "zh-Hant", "翻譯成簡體中文"},
		{"zh-Hant", "zh-Hans", "翻译成繁体中文"},
	} {
		out, err := Build(Input{Task: Translate, MainLanguage: c.main, TargetLanguage: c.target, Text: "Good morning"})
		if err != nil || !strings.Contains(out.System, c.want) {
			t.Errorf("%+v: %v\n%s", c, err, out.System)
		}
	}
	if got := TranslateInto("en", "zh-Hant", "Good morning, team."); got != "zh-Hant" {
		t.Errorf("English back into %q", got)
	}
}

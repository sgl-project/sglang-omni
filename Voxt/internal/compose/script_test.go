package compose

import (
	"strings"
	"testing"
)

// TestPromptScript: the prompt names the script of the main language's tag
// for the user's own dictation, and stays as it was when nothing says one.
func TestPromptScript(t *testing.T) {
	build := func(in Input) Output {
		t.Helper()
		out, err := Build(in)
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	dictation := Input{Task: Transcribe, Cleanup: true, Text: "嗯发给王老师"}
	for _, c := range []struct{ main, name, rule, not string }{
		{"zh-Hant", "繁体中文", "中文一律写成繁体中文", "简体"},
		{"zh-Hans", "简体中文", "中文一律写成简体中文", "繁体"},
	} {
		for _, prompt := range []string{"", "分点写。"} {
			in := dictation
			in.MainLanguage, in.TaskPrompt = c.main, prompt
			system := build(in).System
			if prompt == "" && !strings.Contains(system, c.name) || !strings.Contains(system, c.rule) || strings.Contains(system, c.not) {
				t.Errorf("%s, prompt %q:\n%s", c.main, prompt, system)
			}
		}
		rewrite := build(Input{Task: Rewrite, MainLanguage: c.main, Instruction: "写一封邮件"})
		if !strings.Contains(rewrite.System, strings.Replace(c.rule, "一律", "默认", 1)) {
			t.Errorf("%s, Rewrite:\n%s", c.main, rewrite.System)
		}
	}
	in := dictation
	for _, main := range []string{"zh", "yue", "yue-Hant"} { // no script chosen; Cantonese
		in.MainLanguage = main
		if system := build(in).System; strings.Contains(system, "一律写成") {
			t.Errorf("%s:\n%s", main, system)
		}
	}

	// The example is in the script asked for, or it would teach the other.
	in.MainLanguage = "zh-Hant"
	system := build(in).System
	example := system[strings.LastIndex(system, "<input>"):]
	if strings.ContainsAny(example, "这个们说时发") {
		t.Errorf("a Simplified example:\n%s", example)
	}
}

// TestTranslateScript: a translation into Chinese is in the target's
// script, else in the user's.
func TestTranslateScript(t *testing.T) {
	for _, c := range []struct{ target, main, want string }{
		{"zh", "zh-Hant", "繁体中文"},
		{"zh-Hans", "zh-Hant", "简体中文"},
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

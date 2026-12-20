package voxtcore

import (
	"context"
	"strings"
	"testing"
)

// FixedTemplate keeps the template set the main language picks: a mostly Chinese text on auto language is asked
// with the same system prompt as an English one, and without the switch it still flips to the Chinese set.
func TestFixedTemplateKeepsTheTemplateSet(t *testing.T) {
	system := func(text string, fixed bool) string {
		prep, err := Prepare(context.Background(), ProcessRequest{Task: "transcribe", Text: text, MainLanguage: "auto",
			Feature: Feature{Cleanup: true}, FixedTemplate: fixed})
		if err != nil || len(prep.Parts) == 0 {
			t.Fatalf("prepare: %v, %d parts", err, len(prep.Parts))
		}
		return prep.Parts[0][0].Content
	}
	english := "We should ship the beta on Friday and fix the crash on launch first."
	chinese := "We should ship it. " + strings.Repeat("我觉得这个方案还需要再讨论一下，下周再定。", 3)
	if system(chinese, false) == system(english, false) {
		t.Fatal("off: a mostly Chinese text no longer switches template set; the control is gone")
	}
	if system(chinese, true) != system(english, true) {
		t.Fatal("on: a mostly Chinese text switched to another template set")
	}
}

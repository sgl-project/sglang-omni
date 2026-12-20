package voxtcore

import (
	"context"
	"strings"
	"testing"
)

// PartLanguage asks a Chinese part of a mostly English text with the Chinese template set and leaves the English
// part as it was; without the switch both parts share the English set.
func TestPartLanguageGivesEachPartItsOwnTemplate(t *testing.T) {
	en := strings.Repeat("We still need the two estimates to converge before the review on Friday afternoon. ", 6)
	zh := "嗯，我觉得这个方案还需要再讨论一下，我们下周再定吧。"
	text := en + "We need the numbers to converge." + zh
	systems := func(req ProcessRequest) []string {
		prep, err := Prepare(context.Background(), req)
		if err != nil {
			t.Fatal(err)
		}
		var out []string
		for _, p := range prep.Parts {
			out = append(out, p[0].Content)
		}
		return out
	}
	req := ProcessRequest{Task: "transcribe", Text: text, MainLanguage: "auto", Feature: Feature{Cleanup: true}, StopBeforeCJK: true}
	off := systems(req)
	if len(off) < 2 || off[0] != off[len(off)-1] {
		t.Fatalf("off: %d parts, want at least 2 sharing one system prompt", len(off))
	}
	req.PartLanguage = true
	on := systems(req)
	chinese := systems(ProcessRequest{Task: "transcribe", Text: zh, MainLanguage: "zh", Feature: Feature{Cleanup: true}})[0]
	if on[0] != off[0] || on[len(on)-1] != chinese {
		t.Fatal("on: the English part should keep its template and the Chinese part take the Chinese one")
	}
}

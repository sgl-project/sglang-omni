package eval

import (
	"path/filepath"
	"testing"
)

func TestLoadPolishSuiteAndDeterministicChecks(t *testing.T) {
	set, err := LoadPolish(filepath.Join("..", "..", "testdata", "eval"))
	if err != nil {
		t.Fatalf("LoadPolish: %v", err)
	}
	if len(set.Cases) < 12 {
		t.Fatalf("expected >=12 polish eval cases, got %d", len(set.Cases))
	}

	// Paragraph count failure catches unbroken walls of text.
	paraCase := PolishCase{
		ID:            "p1",
		Task:          "transcribe",
		Lang:          "zh",
		Input:         "第一段话题内容在这里，讲完了产品设计稿和排期。另外还有第二个话题，关于线上白屏的修复方案和热修时间。",
		Must:          []string{"产品设计稿", "白屏"},
		MinParagraphs: 2,
		MaxParagraphs: 3,
	}
	wall := CheckPolish(paraCase, "产品设计稿排期已定。另外线上白屏修复方案和热修时间已确认。", "")
	if wall.OK() || wall.Paragraphs != 1 || wall.ParagraphFault == "" {
		t.Fatalf("expected wall-of-text to fail paragraph check, got %+v", wall)
	}
	split := CheckPolish(paraCase, "产品设计稿排期已定。\n\n另外，线上白屏修复方案和热修时间已确认。", "")
	if !split.OK() || split.Paragraphs != 2 {
		t.Fatalf("expected 2-paragraph output to pass, got %+v (%s)", split, split.Faults())
	}

	// Anti-over-bulleting catches forced lists on short chat messages.
	shortCase := PolishCase{
		ID:         "s1",
		Task:       "transcribe",
		Lang:       "zh",
		Input:      "我先去楼下拿个快递，然后再回来跟你对一下那个表格。",
		Must:       []string{"快递", "表格"},
		ForbidList: true,
	}
	overBulleted := CheckPolish(shortCase, "- 先去楼下拿快递\n- 回来对表格", "")
	if overBulleted.OK() || overBulleted.ListFault == "" {
		t.Fatalf("expected over-bulleted short chat to fail, got %+v", overBulleted)
	}

	// Anti-AI-cliché and meta-leak gates trigger cleanly.
	cliche := CheckPolish(shortCase, "以下是整理后的文本：综上所述，先去楼下拿快递再对表格。", "")
	if len(cliche.MetaLeak) == 0 || len(cliche.AICliches) == 0 {
		t.Fatalf("expected meta leak and AI cliche to be flagged, got %+v", cliche)
	}

	// Stitch fault catches double punctuation left by incremental chunk joins.
	stitched := CheckPolish(shortCase, "先去楼下拿快递。。回来再跟你对表格。", "")
	if stitched.OK() || stitched.StitchFault == "" {
		t.Fatalf("expected broken punctuation stitch to fail, got %+v", stitched)
	}

	// Verify multi-turn streaming evaluation cases are present and derived cleanly.
	multiTurnCount := 0
	for _, c := range set.Cases {
		if len(c.Turns) >= 2 {
			multiTurnCount++
			if c.Input == "" {
				t.Fatalf("multi-turn case %s has empty derived Input", c.ID)
			}
		}
	}
	if multiTurnCount < 8 {
		t.Fatalf("expected >=8 multi-turn cases, got %d", multiTurnCount)
	}
}

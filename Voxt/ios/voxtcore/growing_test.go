package voxtcore

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
	"unicode/utf8"
)

// The app asks for a recording's parts every few seconds while it grows and cleans the settled ones (all but the
// last) early; the final reuses an answer only when its part's messages are the same. So every part a transcript
// settles must be a part of any longer transcript that starts with it.
func TestPrepareKeepsSettledPartsAsSpeechGrows(t *testing.T) {
	sentences := []string{"嗯，我们下周三下午三点开个会，讨论一下 Q3 的预算。", "那个 roadmap 还没定，先别发给客户。",
		"然后 API 的文档要更新一下，尤其是 POST 和 PATCH 两个接口。", "我觉得这个方案可以，但是 timeline 有点紧。",
		"对，还有测试环境的 deploy 脚本得改。", "不，改成周四上午十点。"}
	var b strings.Builder
	for i := 0; b.Len() < 4500; i++ {
		b.WriteString(sentences[(i*7)%len(sentences)])
	}
	full := b.String()
	parts := func(text string) []string {
		prep, err := Prepare(context.Background(), ProcessRequest{Task: "transcribe", Text: text, MainLanguage: "zh", Feature: Feature{Cleanup: true}})
		if err != nil {
			t.Fatal(err)
		}
		var out []string
		for _, p := range prep.Parts {
			raw, _ := json.Marshal(p)
			out = append(out, string(raw))
		}
		return out
	}
	final := parts(full)
	if len(final) < 4 {
		t.Fatalf("%d parts, want a long recording", len(final))
	}
	settled := 0
	for n := 40; n < utf8.RuneCountInString(full); n += 13 { // cuts inside sentences too, as a live transcript has
		grown := parts(string([]rune(full)[:n]))
		for i, p := range grown[:len(grown)-1] {
			if p != final[i] {
				t.Fatalf("at %d characters part %d of %d is not the final's part %d", n, i+1, len(grown), i+1)
			}
			settled++
		}
	}
	if settled == 0 {
		t.Fatal("no part settled while the speech grew")
	}
}

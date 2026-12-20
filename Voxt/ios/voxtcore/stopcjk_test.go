package voxtcore

import (
	"context"
	"strings"
	"testing"
)

// The request's StopBeforeCJK reaches the part cutting: "converge.嗯" ends the English sentence only when it is on,
// and the switch does not outlive the request.
func TestStopBeforeCJKFollowsTheRequest(t *testing.T) {
	en := strings.Repeat("We still need the two estimates to converge before the review on Friday afternoon. ", 6)
	text := en + "We need the numbers to converge.嗯，我觉得这个方案还需要再讨论一下，我们下周再定吧。" + strings.Repeat("这件事先放一放，等数据出来以后再说。", 6)
	parts := func(on bool) []string {
		req := ProcessRequest{Task: "transcribe", Text: text, MainLanguage: "auto", Feature: Feature{Cleanup: true}, StopBeforeCJK: on}
		prep, err := Prepare(context.Background(), req)
		if err != nil {
			t.Fatal(err)
		}
		var out []string
		for _, p := range prep.Parts {
			out = append(out, p[len(p)-1].Content)
		}
		return out
	}
	glued := func(ps []string) bool {
		for _, p := range ps {
			if strings.Contains(p, "converge.嗯") {
				return true
			}
		}
		return false
	}
	if off := parts(false); !glued(off) {
		t.Fatalf("off: no part holds \"converge.嗯\" (%d parts)", len(off))
	}
	if on := parts(true); glued(on) {
		t.Fatalf("on: a part still holds \"converge.嗯\" (%d parts)", len(on))
	}
	if off := parts(false); !glued(off) {
		t.Fatal("the switch outlived the request that turned it on")
	}
}

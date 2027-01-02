package session

import (
	"fmt"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestSameBreaks: what Transcribe.CleanAskOnPunctuation counts as other
// punctuation.
func TestSameBreaks(t *testing.T) {
	for _, c := range []struct {
		old, text string
		same      bool
	}{
		{"我不同意。他去", "我不同意他去", false},
		{"评审里提过，对旧版的优化都得保留", "评审里提过对旧版的优化，都得保留", false},
		{"这个界面挺好的，点叉是关闭点，问号是帮助", "这个界面挺好的，点叉是关闭，点问号是帮助", false},
		{"我们走吧。他不来", "我们走吧，他不来", false},
		{"I didn't. Go home", "I didn't go home", false},
		{"我们周三开会", "我们周三开会。", true},
		{"我们周三开会 地点在二楼", "我们周三开会，地点在二楼", true},
		{"We ship the new build on friday", "We ship the new build, on Friday.", true},
		{"版本是 1.2，发了", "版本是 1.2，发了", true},
		{"呃，我们走，他来", "我们走，他来", true},
		{"我们周三开会，地点在二楼", "我们周四开会，地点在二楼", true},
		{"我们周三开会，地点在二楼", "我们周四开会地点在二楼", false},
	} {
		if got := sameBreaks(c.old, c.text); got != c.same {
			t.Errorf("%q and %q: %v, want %v", c.old, c.text, got, c.same)
		}
	}
}

// TestHeadStartPunctuation: with Transcribe.CleanAskOnPunctuation on, a Final
// with other punctuation than the text asked about is asked about again.
func TestHeadStartPunctuation(t *testing.T) {
	const live, final, early = "我不同意。他去", "我不同意他去", "我不同意。他去。"
	for _, on := range []bool{false, true} {
		t.Run(fmt.Sprint(on), func(t *testing.T) {
			model := newControlledLiveLLM(false)
			t.Cleanup(model.close)
			h := newHeadSession(t, &fakeStreamer{partials: []string{live}, final: final}, model, func(_ *headSession, s *settings.Settings) {
				s.Features.Transcribe.CleanAskOnPunctuation = on
			})
			h.pause()
			call := waitLiveCall(t, model, "a request at the pause")
			h.m.Stop(h.id)
			want, asks := early, 1
			if on {
				fresh := waitLiveCall(t, model, "the Final's request")
				want, asks = "我不同意他去。", 2
				fresh.complete(t, want, nil)
			} else {
				call.complete(t, early, nil)
			}
			if end := h.rec.wait(t); end.Result != want || end.Problem != nil {
				t.Errorf("result %q, problem %+v, want %q", end.Result, end.Problem, want)
			}
			if n := model.requestCount(); n != asks {
				t.Errorf("%d requests, want %d", n, asks)
			}
		})
	}
}

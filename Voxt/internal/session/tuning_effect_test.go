package session

import (
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// The Dictation clean-up rows each change what reaches the language
// model; each test here sets one and checks the change against the test
// of Voxt's own value named in its comment.

// TestPartsTogetherTuned: with 2 parts at once, a long dictation's parts
// are asked 2 at a time (TestLongDictationTogetherLimit: partsTogether).
func TestPartsTogetherTuned(t *testing.T) {
	const together = 2
	long := numbered(120)
	pieces := compose.Pieces(long)
	g := newGatedLLM(pieces, make([]string, len(pieces)))
	for i := range g.answers {
		g.answers[i] = "答。"
	}
	h := newHarness(t, &fakeFile{text: long}, g, func(_ *Config, s *settings.Settings) { s.Tuning.Clean.PartsTogether = together })
	h.remote = true
	h.speak(h.start(), 5)
	for range together {
		<-g.begun
	}
	select {
	case i := <-g.begun:
		t.Fatalf("piece %d asked beside %d others", i, together)
	case <-time.After(50 * time.Millisecond):
	}
	for _, ch := range g.let {
		close(ch)
	}
	h.rec.wait(t)
	if g.most != together {
		t.Errorf("%d at once, want %d", g.most, together)
	}
}

// TestLiveBlockCharsTuned: with blocks of 100 characters, the second
// sentence is asked alone, the first kept as a block (TestLivePolishBlocks:
// five sentences make one block).
func TestLiveBlockCharsTuned(t *testing.T) {
	model := newLiveLLM()
	r := newEarlyUnitRun(t, model, nil)
	r.settings.Tuning.Clean.LiveBlockChars = 100
	s := liveSentences(2) // 57 characters each
	r.hearLive(s[0])
	waitLive(t, r, s[0])
	r.hearLive(s[0] + " " + s[1])
	waitLive(t, r, s[1])
}

// TestLiveContextCharsTuned: with 50 characters before a block, the third
// block is asked with the last 50 of the cleaned text before it
// (TestLivePolishBoundsTheContext: the second block's whole answer).
func TestLiveContextCharsTuned(t *testing.T) {
	model := newLiveLLM()
	r := newEarlyUnitRun(t, model, nil)
	r.settings.Tuning.Clean.LiveContextChars = 50
	s := liveSentences(15)
	speakLive(t, r, s)
	before := liveContext("["+strings.Join(s[5:10], " ")+"]", 50)
	if want := compose.BeforeMessage(before, s[10]); len([]rune(before)) != 50 {
		t.Fatalf("before %q", before)
	} else {
		for _, req := range model.requests() {
			if inputOf(req) == s[10] {
				if user := req.Messages[len(req.Messages)-1].Content; user != want {
					t.Errorf("the third block was asked with %q, want %q", user, want)
				}
				return
			}
		}
	}
	t.Fatal("the third block was not asked alone")
}

// TestHeadPauseTuned: after 700 ms of silence the head start's pause is
// heard with Voxt's 500 ms, and not with 900 ms until 900 ms have passed.
func TestHeadPauseTuned(t *testing.T) {
	for _, c := range []struct {
		pauseMS   int
		quietAt7  bool
		quietAt10 bool
	}{{0, true, true}, {900, false, true}} {
		r := newEarlyUnitRun(t, &fakeLLM{}, nil)
		r.settings.Tuning.Clean.HeadPauseMS = c.pauseMS
		r.silent = make(chan bool, 1)
		w := r.watchPauses()
		for range 10 {
			w.hear(frame)
		}
		if w.quiet.Load() {
			t.Fatalf("pause %d ms: quiet while speaking", c.pauseMS)
		}
		for i := 1; i <= 10; i++ {
			w.hear(quietFrame)
			if i == 7 && w.quiet.Load() != c.quietAt7 {
				t.Errorf("pause %d ms: quiet %t after 700 ms", c.pauseMS, w.quiet.Load())
			}
		}
		if w.quiet.Load() != c.quietAt10 {
			t.Errorf("pause %d ms: quiet %t after a second", c.pauseMS, w.quiet.Load())
		}
	}
}

// TestHeadAsksTuned: with 3 asks ahead, a long recording sends 3 requests
// while it records (TestHeadStartAsks: headAsks).
func TestHeadAsksTuned(t *testing.T) {
	const asks = 3
	partials := make([]string, 100)
	for i := range partials {
		partials[i] = fmt.Sprintf("we ship build %d", max(i, 20))
	}
	model := &fakeLLM{text: "Cleaned."}
	h := newHeadSession(t, &fakeStreamer{partials: partials, final: partials[len(partials)-1]}, model,
		func(_ *headSession, s *settings.Settings) { s.Tuning.Clean.HeadAsks = asks })
	h.pause()
	h.sent(len(partials))
	if n := len(model.requests()); n != asks {
		t.Errorf("%d requests while recording, want %d", n, asks)
	}
	h.m.Stop(h.id)
	h.rec.wait(t)
}

// TestHeadKeepTuned: with 1 answer kept ahead, a second text gives up the
// first one's request (TestHeadStartKeeps: headKeep).
func TestHeadKeepTuned(t *testing.T) {
	model := newControlledLiveLLM(false)
	t.Cleanup(model.close)
	r := newHeadRun(t, model)
	r.settings.Tuning.Clean.HeadKeep = 1
	if !r.head.ask("we ship") {
		t.Fatal("not asked")
	}
	first := waitLiveCall(t, model, "we ship")
	if !r.head.ask("we ship it") {
		t.Fatal("not asked")
	}
	second := waitLiveCall(t, model, "we ship it")
	givenUp(t, first, "the first request")
	if second.ctx.Err() != nil {
		t.Error("the newest request was given up")
	}
	r.head.drop()
}

// TestLiveMaxTermsTuned: a dictionary of 5 terms cleans up while you
// speak with Voxt's 30, and waits for Stop with 3.
func TestLiveMaxTermsTuned(t *testing.T) {
	var terms []store.Term
	for i := range 5 {
		terms = append(terms, store.Term{ID: fmt.Sprint(i), Term: fmt.Sprintf("Term%d", i), Enabled: true})
	}
	for _, most := range []int{0, 3} {
		model := newLiveLLM()
		r := newEarlyUnitRun(t, model, terms)
		r.settings.Tuning.Clean.LiveMaxTerms = most
		r.hearLive("Hello there.")
		if live := r.live != nil; live != (most == 0) {
			t.Errorf("at most %d terms: cleaning up while recording %t", most, live)
		}
	}
}

// TestLiveOnLocalLLMTuned: with the switch on, a language model on this
// Mac cleans up while you speak (TestLivePolishOff: off, it waits).
func TestLiveOnLocalLLMTuned(t *testing.T) {
	model := newLiveLLM()
	r := newEarlyUnitRun(t, model, nil)
	r.svc.LLMInfo.ID = "ollama"
	r.settings.Tuning.Clean.LiveOnLocalLLM = true
	r.hearLive("Hello there.")
	if r.live == nil {
		t.Fatal("no clean-up while recording")
	}
	waitLive(t, r, "Hello there.")
}

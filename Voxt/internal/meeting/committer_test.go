package meeting

import (
	"testing"
	"time"
)

func TestUncommittedSuffix(t *testing.T) {
	tests := []struct {
		cumulative, committed, want string
	}{
		{"今天下午开会", "", "今天下午开会"},
		{"今天下午开会", "今天下午", "开会"},
		{"今天下午开会。好的", "今天下午开会", "好的"},
		{"今天下午开会", "今天下午开会", ""},
		{"今天下午开会吧", "今天下午开会", "吧"},
		{"好的", "今天下午开会", "好的"},
		// The model revised the committed tail: emit only what follows the shared prefix (#3431).
		{"今天下午开会吧", "今天下午开个", "会吧"},
		{"今天下午很好", "今天下午开会", "很好"},
		{"We tested with 15 speakers. Thank you.", "We tested with fifteen speakers.", "15 speakers. Thank you."},
		{"We tested with 15 speakers.", "We tested with new speakers.", "15 speakers."},
		{"We tested with 15 speakers.", "We tested with five speakers.", "15 speakers."},
		{"We tested with fifteen speakers. 15 speakers.", "We tested with fifteen speakers.", "15 speakers."},
		{"We tested with new speakers. Thank you.", "We tested with fifteen speakers.", "new speakers. Thank you."},
		// 12-19 trial: the model respelled the committed word; its second half is not a new line.
		{"We use SG Lang. The core", "We use SGLang,", "The core"},
		{"We use SGLang. The core", "We use SG Lang,", "The core"},
		{"We use sglang. The core", "We use SGLang,", "The core"},
		{"We use SGLanguage tools", "We use SG Lang,", "Language tools"},
		{"They said go, go on.", "They said go.", "go on."},
		{"We use SG La", "We use SGLang,", ""},
	}
	for _, tc := range tests {
		got := uncommittedSuffix(tc.cumulative, tc.committed)
		if got != tc.want {
			t.Errorf("uncommittedSuffix(%q, %q) = %q, want %q", tc.cumulative, tc.committed, got, tc.want)
		}
	}
}

func TestCaptionRevisedEnding(t *testing.T) {
	for _, tc := range []struct{ first, next, want string }{
		{"We tested with fifteen speakers.", "We tested with 15 speakers. Thank you.", "Thank you."},
		{"We tested with 15. Main speakers.", "We tested with 15. Speakers. Thank you.", "Thank you."},
		{"We tested with fifteen speakers.", "We tested with 15 speakers.", ""},
		{"We tested with fifteen speakers.", "We tested with fifteen speakers. 15 speakers.", "15 speakers."},
		{"We tested with fifteen speakers.", "Two speakers.", "Two speakers."},
		{"We tested with fifteen speakers.", "We tested with different people.", "different people."},
		// Review, 12-16: the cut word came through as it was, so what follows is new words.
		{"They said go.", "They said go, don't go. Wait here.", "don't go. Wait here."},
		// A clause cut is reworded like a sentence.
		{"We tested with fifteen speakers,", "We tested with 15 speakers, and more.", "and more."},
		// 12-19 trial: a dictionary hint made the model switch a term's spelling after the cut.
		{"Our framework, SGLang,", "Our framework, SG Lang. The core of it.", "The core of it."},
		{"Our framework, SG Lang,", "Our framework, SGLang. The core of it.", "The core of it."},
	} {
		c := Committer{captionLimit: 5 * time.Second}
		c.Partial(tc.first)
		c.Tick(time.Second, silenceFinalizeLive)
		c.Partial(tc.next)
		if got := c.Live(); got != tc.want {
			t.Errorf("%q after %q: got %q, want %q", tc.next, tc.first, got, tc.want)
		}
	}
}

func TestCommitterSilenceFinalize(t *testing.T) {
	var c Committer
	base := 2 * time.Second
	c.BeginPhrase(0)
	c.Partial("今天")
	c.Partial("今天下午")
	c.Partial("今天下午开会")
	seg, ok := c.Tick(base, silenceFinalizeLive)
	if !ok {
		t.Fatal("expected commit after silence")
	}
	if seg.Text != "今天下午开会" {
		t.Fatalf("text %q", seg.Text)
	}
	if seg.End != base {
		t.Fatalf("end %v", seg.End)
	}

	c.Partial("今天下午开会。好的")
	seg, ok = c.Tick(base+time.Second, silenceFinalizeLive)
	if !ok || seg.Text != "好的" {
		t.Fatalf("second commit got %q ok=%v", seg.Text, ok)
	}
}

func TestCommitterMaxSegment(t *testing.T) {
	var c Committer
	c.BeginPhrase(0)
	c.Partial("还在说")
	seg, ok := c.Tick(maximumLiveSegment, 0)
	if !ok || seg.Text != "还在说" {
		t.Fatalf("max segment commit got %q ok=%v", seg.Text, ok)
	}
}

func TestCommitterFinal(t *testing.T) {
	var c Committer
	c.BeginPhrase(0)
	c.Partial("第一句")
	if _, ok := c.Tick(2*time.Second, silenceFinalizeLive); !ok {
		t.Fatal("first commit")
	}
	c.Partial("第一句第二句")
	seg, ok := c.Final("第一句第二句", 3*time.Second)
	if !ok {
		t.Fatal("expected final commit")
	}
	if seg.Text != "第二句" {
		t.Fatalf("final tail %q", seg.Text)
	}
	if !seg.Final {
		t.Fatal("want final flag")
	}
}

func TestCommitterLive(t *testing.T) {
	var c Committer
	c.Partial("你好世界")
	if g := c.Live(); g != "你好世界" {
		t.Fatalf("live %q", g)
	}
	c.committed = "你好"
	if g := c.Live(); g != "世界" {
		t.Fatalf("live after partial commit %q", g)
	}
}

// TestCommitterPauseRevisedTail replays #3431: a pause commits a provisional
// tail, the model then revises it, and the next bubble must not repeat the sentence.
func TestCommitterPauseRevisedTail(t *testing.T) {
	var c Committer
	c.BeginPhrase(0)
	c.Partial("Yeah,你看这个应该都可以。但是你选不同的语言，它就会倾向于去翻译个问题。")
	if _, ok := c.Tick(time.Second, silenceFinalizeLive); !ok {
		t.Fatal("expected commit after pause")
	}
	c.Partial("Yeah,你看这个应该都可以。但是你选不同的语言，它就会倾向于去翻译更加，呃，你选的那个语言。")
	if g := c.Live(); g != "更加，呃，你选的那个语言。" {
		t.Fatalf("live after revision %q", g)
	}
	seg, ok := c.Tick(2*time.Second, silenceFinalizeLive)
	if !ok || seg.Text != "更加，呃，你选的那个语言。" {
		t.Fatalf("second commit got %q ok=%v", seg.Text, ok)
	}
}

// TestCommitterForcedCut covers #3987 at the committer: a long phrase ends at
// a short pause, and only a cut with no pause drops the trailing full stop.
func TestCommitterForcedCut(t *testing.T) {
	tests := []struct {
		name, partial string
		phrase, quiet time.Duration
		want          string
		commit        bool
	}{
		{"short pause, short phrase", "然后", time.Second, shortPauseLive, "", false},
		{"short pause, long phrase", "它就是因为。", longPhraseLive, shortPauseLive, "它就是因为。", true},
		{"forced cut zh", "它就。", maximumLiveSegment, 0, "它就", true},
		{"forced cut en", "so I think the.", maximumLiveSegment, 0, "so I think the", true},
		{"forced cut keeps question mark", "还是说？", maximumLiveSegment, 0, "还是说？", true},
		{"forced cut, no punctuation", "还在说", maximumLiveSegment, 0, "还在说", true},
	}
	for _, tc := range tests {
		var c Committer
		c.BeginPhrase(0)
		c.Partial(tc.partial)
		seg, ok := c.Tick(tc.phrase, tc.quiet)
		if ok != tc.commit || seg.Text != tc.want {
			t.Errorf("%s: got %q ok=%v, want %q ok=%v", tc.name, seg.Text, ok, tc.want, tc.commit)
		}
	}

	// The next bubble continues after the cut, not after the dropped full stop.
	var c Committer
	c.BeginPhrase(0)
	c.Partial("它就。")
	c.Tick(maximumLiveSegment, 0)
	c.Partial("它就是因为我。")
	if g := c.Live(); g != "是因为我。" {
		t.Fatalf("live after forced cut %q", g)
	}
}

func TestCaptionCutsAtPunctuation(t *testing.T) {
	limit := 3 * time.Second
	steps := []struct {
		partial string
		at      time.Duration
		want    string // "" = no commit yet
	}{
		{"Let me show you some numbers. On a laptop, the first", limit, "Let me show you some numbers."},
		{"Let me show you some numbers. On a laptop, the first words appear about", 2 * limit, "On a laptop,"},
		// No mark yet: wait rather than cut mid-clause, up to twice the limit.
		{"Let me show you some numbers. On a laptop, the first words appear about one second after", 3 * limit, ""},
		{"Let me show you some numbers. On a laptop, the first words appear about one second after they", 4 * limit, "the first words appear about one second after they"},
		{"Let me show you some numbers. On a laptop, the first words appear about one second after they are spoken. It costs 3.5", 5 * limit, "are spoken."},
	}
	c := Committer{captionLimit: limit}
	c.BeginPhrase(0)
	for _, s := range steps {
		c.Partial(s.partial)
		seg, ok := c.Tick(s.at, 0)
		if ok != (s.want != "") || seg.Text != s.want {
			t.Fatalf("at %v: got %q ok=%v, want %q", s.at, seg.Text, ok, s.want)
		}
	}
	if got := c.Live(); got != "It costs 3.5" {
		t.Fatalf("live %q", got)
	}

	// A breath mid-sentence ends the caption at its punctuation too; a real pause takes the rest.
	c = Committer{captionLimit: limit}
	c.BeginPhrase(0)
	c.Partial("Let me show you some numbers. On a laptop, the first.")
	if seg, ok := c.Tick(longPhraseLive, shortPauseLive); !ok || seg.Text != "Let me show you some numbers." {
		t.Fatalf("breath: got %q ok=%v", seg.Text, ok)
	}
	if seg, ok := c.Tick(longPhraseLive+time.Second, silenceFinalizeLive); !ok || seg.Text != "On a laptop, the first." {
		t.Fatalf("pause: got %q ok=%v", seg.Text, ok)
	}
}

// Review of #5312: after a cut at punctuation the model reworded the cut
// sentence, and the next caption repeated it ("15 speakers. They come…").
func TestCaptionCutThenReworded(t *testing.T) {
	limit := 3 * time.Second
	c := Committer{captionLimit: limit}
	c.BeginPhrase(0)
	c.Partial("We have fifteen speakers. They come from")
	if seg, ok := c.Tick(limit, 0); !ok || seg.Text != "We have fifteen speakers." {
		t.Fatalf("first: got %q ok=%v", seg.Text, ok)
	}
	c.Partial("We have 15 speakers. They come from Asia and Europe. Next")
	if seg, ok := c.Tick(2*limit, 0); !ok || seg.Text != "They come from Asia and Europe." {
		t.Fatalf("second: got %q ok=%v", seg.Text, ok)
	}
}

func TestClauseEnd(t *testing.T) {
	for in, want := range map[string]string{
		"它就是因为。所以我们，":                      "它就是因为。",
		"版本 3.5 很快，但是":                     "版本 3.5 很快，",
		"so I think the.":                  "",
		"I spoke to Dr. Lee about":         "",
		"The U.S. market is growing, and":  "The U.S. market is growing,",
		"Ask Mr. Smith. He knows, I think": "Ask Mr. Smith.",
		"Plan B. That one":                 "",
		"no marks at all":                  "",
	} {
		if got := in[:clauseEnd(in)]; got != want {
			t.Errorf("clauseEnd(%q) = %q, want %q", in, got, want)
		}
	}
}

// Review, 12-16: cuts at 3, 6 and 9 s all started at 0, so a mic reply to
// the first second's system audio was taken for its echo. Each piece starts
// where the last ended; its speech window still reaches back.
func TestCutsInARowKeepTheirTimes(t *testing.T) {
	c := Committer{captionLimit: 3 * time.Second}
	c.BeginPhrase(0)
	text := ""
	var starts []time.Duration
	for i, word := range []string{"One, two", "three, four", "five, six"} {
		text += " " + word
		c.Partial(text)
		seg, ok := c.Tick(time.Duration(3*(i+1))*time.Second, 0)
		if !ok {
			t.Fatalf("no cut at %ds", 3*(i+1))
		}
		starts = append(starts, seg.Start)
		if seg.Start-seg.heardEarlier != 0 {
			t.Fatalf("piece %d's speech window starts at %v", i, seg.Start-seg.heardEarlier)
		}
	}
	if starts[0] != 0 || starts[1] != 3*time.Second || starts[2] != 6*time.Second {
		t.Fatalf("pieces start at %v", starts)
	}
}

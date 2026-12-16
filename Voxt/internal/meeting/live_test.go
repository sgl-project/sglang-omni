package meeting

import (
	"cmp"
	"context"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

type liveFakeStreamer struct {
	mu      sync.Mutex
	streams []*liveFakeStream
	partial string // partial text each Send reports; "" means "line"
	reqs    []asr.StreamRequest
}

func (f *liveFakeStreamer) Caps() asr.Caps { return asr.Caps{Stream: true} }

func (f *liveFakeStreamer) Open(_ context.Context, req asr.StreamRequest) (asr.Stream, error) {
	s := &liveFakeStream{events: make(chan asr.Event, 8), partial: f.partial}
	if s.partial == "" {
		s.partial = "line"
	}
	f.mu.Lock()
	f.streams = append(f.streams, s)
	f.reqs = append(f.reqs, req)
	f.mu.Unlock()
	return s, nil
}

type liveFakeStream struct {
	mu      sync.Mutex
	data    []byte
	closed  bool
	done    bool
	events  chan asr.Event
	partial string
	final   string // the Final's text; "" means "line"
}

func (s *liveFakeStream) Send(pcm []byte) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed || s.done {
		return &asr.Error{Kind: asr.KindProtocol, Detail: "ended"}
	}
	s.data = append(s.data, pcm...)
	select {
	case s.events <- asr.Event{Kind: asr.EventPartial, Text: s.partial}:
	default:
	}
	return nil
}

func (s *liveFakeStream) Finish() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.done {
		return nil
	}
	s.done = true
	final := cmp.Or(s.final, "line")
	s.events <- asr.Event{Kind: asr.EventFinal, Text: final, Result: asr.Result{Text: final}}
	close(s.events)
	return nil
}

func (s *liveFakeStream) Close() {
	s.mu.Lock()
	s.closed = true
	s.mu.Unlock()
}

func (s *liveFakeStream) Events() <-chan asr.Event { return s.events }

type tickingClock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *tickingClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}

func (c *tickingClock) advance(d time.Duration) {
	c.mu.Lock()
	c.t = c.t.Add(d)
	c.mu.Unlock()
}

func speechPCM(ms time.Duration, rate int) []byte {
	n := int(ms.Seconds() * float64(rate))
	out := make([]byte, n*2)
	for i := 0; i < n; i++ {
		if i%80 < 40 {
			out[i*2], out[i*2+1] = 0, 0x10 // about -18 dBFS: the VAD hears it
		}
	}
	return out
}

func silencePCM(ms time.Duration, rate int) []byte {
	n := int(ms.Seconds() * float64(rate))
	return make([]byte, n*2)
}

func TestLiveStreamRotateAtTenMinutes(t *testing.T) {
	fs := &liveFakeStreamer{}
	clk := &tickingClock{t: time.Unix(0, 0)}
	var live Live
	live.Clock = clk.Now
	live.Streamer = fs
	live.Req = asr.StreamRequest{SampleRate: 16000}
	live.Speech = NewSpeech(16000, nil)
	ctx := context.Background()
	if err := live.Open(ctx); err != nil {
		t.Fatal(err)
	}
	rate := 16000
	frame := speechPCM(time.Second, rate)
	for i := 0; i < 600; i++ {
		clk.advance(time.Second)
		if err := live.Push(ctx, frame); err != nil {
			t.Fatal(err)
		}
	}
	// One more phrase then silence to commit; rotation runs at the commit point.
	clk.advance(800 * time.Millisecond)
	if err := live.Push(ctx, silencePCM(800*time.Millisecond, rate)); err != nil {
		t.Fatal(err)
	}
	fs.mu.Lock()
	n := len(fs.streams)
	first := append([]byte(nil), fs.streams[0].data...)
	var rest []byte
	for i := 1; i < n; i++ {
		rest = append(rest, fs.streams[i].data...)
	}
	fs.mu.Unlock()
	if n < 2 {
		t.Fatalf("want stream rotation at 10m commit, streams=%d", n)
	}
	if len(first) == 0 || len(rest) == 0 {
		t.Fatal("expected audio on both streams")
	}
}

func TestLiveStreamRotateStalePartial(t *testing.T) {
	clk := &tickingClock{t: time.Unix(0, 0)}
	var live Live
	live.Clock = clk.Now
	live.streamOpen = clk.Now()
	if live.stalePartial(true) {
		t.Fatal("too early")
	}
	clk.advance(stalePartialLive + time.Second)
	live.gotPartial = false
	if !live.stalePartial(true) {
		t.Fatal("expected stale partial while speaking")
	}
}

func TestLiveStreamContinuityOnRotate(t *testing.T) {
	fs := &liveFakeStreamer{}
	clk := &tickingClock{t: time.Unix(0, 0)}
	var live Live
	live.Clock = clk.Now
	live.Streamer = fs
	live.Req = asr.StreamRequest{SampleRate: 16000}
	live.Speech = NewSpeech(16000, nil)
	ctx := context.Background()
	if err := live.Open(ctx); err != nil {
		t.Fatal(err)
	}
	rate := 16000
	var sent []byte
	frame := speechPCM(50*time.Millisecond, rate)
	for i := 0; i < 20; i++ {
		clk.advance(50 * time.Millisecond)
		sent = append(sent, frame...)
		if err := live.Push(ctx, frame); err != nil {
			t.Fatal(err)
		}
	}
	if err := live.rotate(ctx, false, true); err != nil {
		t.Fatal(err)
	}
	clk.advance(50 * time.Millisecond)
	sent = append(sent, frame...)
	if err := live.Push(ctx, frame); err != nil {
		t.Fatal(err)
	}
	fs.mu.Lock()
	var got []byte
	for _, s := range fs.streams {
		got = append(got, s.data...)
	}
	fs.mu.Unlock()
	if len(got) != len(sent) {
		t.Fatalf("audio bytes: sent %d got %d", len(sent), len(got))
	}
}

// TestLiveRotateStartsFreshText: a new stream's text is all new, even when it
// starts like the old stream's committed text.
func TestLiveRotateStartsFreshText(t *testing.T) {
	old := &liveFakeStream{events: make(chan asr.Event), done: true}
	close(old.events)
	live := Live{Clock: time.Now, Streamer: &liveFakeStreamer{}, stream: old}
	live.committer.Partial("今天下午开会")
	if _, ok := live.committer.Tick(time.Second, silenceFinalizeLive); !ok {
		t.Fatal("expected commit")
	}
	if err := live.rotate(context.Background(), false, true); err != nil {
		t.Fatal(err)
	}
	live.committer.Partial("今天晚上")
	if g := live.LiveText(); g != "今天晚上" {
		t.Fatalf("live after rotate %q", g)
	}
}

// TestLiveRotateFinalDoesNotRepeat replays #3983: the old stream's Final
// recognises its whole audio again, worded differently from the preview,
// and rotating must not commit the already committed minutes again.
func TestLiveRotateFinalDoesNotRepeat(t *testing.T) {
	tests := []struct {
		name, final, want string
	}{
		{"reworded", "今天下午我们开会，先说 Voxt 的进度。然后讲会议功能。还有一点", "还有一点"},
		{"continues", "今天下午开会先说Voxt的进度然后讲会议功能还有一点吗", "还有一点吗"},
		{"empty", "", "还有一点"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			old := &liveFakeStream{events: make(chan asr.Event, 1), done: true}
			old.events <- asr.Event{Kind: asr.EventFinal, Text: tc.final}
			close(old.events)
			var got []string
			live := Live{Clock: time.Now, Streamer: &liveFakeStreamer{}, stream: old,
				OnCommit: func(s Segment) { got = append(got, s.Text) }}
			for i, p := range []string{"今天下午开会", "今天下午开会先说Voxt的进度", "今天下午开会先说Voxt的进度然后讲会议功能"} {
				live.committer.Partial(p)
				if _, ok := live.committer.Tick(time.Duration(i+1)*time.Second, silenceFinalizeLive); !ok {
					t.Fatalf("commit %d", i)
				}
			}
			live.committer.Partial("今天下午开会先说Voxt的进度然后讲会议功能还有一点")
			if err := live.rotate(context.Background(), false, true); err != nil {
				t.Fatal(err)
			}
			if len(got) != 1 || got[0] != tc.want {
				t.Fatalf("rotate committed %q, want [%q]", got, tc.want)
			}
		})
	}
}

// levelModel is a VAD that calls any non-zero frame speech.
type levelModel struct{}

func (levelModel) Feed(pcm []byte) ([]float64, error) {
	for _, b := range pcm {
		if b != 0 {
			return []float64{1}, nil
		}
	}
	return []float64{0}, nil
}
func (levelModel) Chunk() int         { return 160 }
func (levelModel) Threshold() float64 { return 0.5 }
func (levelModel) Close()             {}

// TestLiveSegmentEndsAtBreath replays #3987: a speaker who only takes short
// breaths got a segment every 8 s, each cut mid-sentence and ending in "。".
func TestLiveSegmentEndsAtBreath(t *testing.T) {
	const rate = 16000
	ctx := context.Background()
	open := func(partial string) (*Live, *[]Segment) {
		var got []Segment
		live := &Live{
			Clock:    (&tickingClock{t: time.Unix(0, 0)}).Now,
			Streamer: &liveFakeStreamer{partial: partial},
			Req:      asr.StreamRequest{SampleRate: rate},
			Speech:   NewSpeech(rate, levelModel{}),
			OnCommit: func(s Segment) { got = append(got, s) },
		}
		if err := live.Open(ctx); err != nil {
			t.Fatal(err)
		}
		return live, &got
	}
	push := func(live *Live, pcm []byte) {
		for off := 0; off < len(pcm); off += rate / 10 * 2 { // 100 ms chunks, like the recorder
			if err := live.Push(ctx, pcm[off:min(off+rate/10*2, len(pcm))]); err != nil {
				t.Fatal(err)
			}
		}
	}

	live, got := open("我想问一下，那个插件，它就是因为我对它的理解。")
	push(live, speechPCM(5*time.Second, rate))
	push(live, silencePCM(400*time.Millisecond, rate))
	if len(*got) != 1 {
		t.Fatalf("want a commit at the 0.4 s breath after 5 s of speech, got %d", len(*got))
	}
	if end := (*got)[0].End; end > 5500*time.Millisecond {
		t.Fatalf("segment ended at %v, want the breath near 5.4 s", end)
	}
	if text := (*got)[0].Text; text != "我想问一下，那个插件，它就是因为我对它的理解。" {
		t.Fatalf("pause commit keeps the model's full stop, got %q", text)
	}

	// A short breath early in a phrase is not a boundary yet.
	live, got = open("然后")
	push(live, speechPCM(time.Second, rate))
	push(live, silencePCM(400*time.Millisecond, rate))
	if len(*got) != 0 {
		t.Fatalf("0.4 s breath after 1 s committed %q", (*got)[0].Text)
	}

	// No pause at all: the 8 s cap cuts, without the model's full stop.
	for _, partial := range []string{"然后Typeless就是一个，然后微信书。", "so I think the."} {
		live, got = open(partial)
		push(live, speechPCM(8*time.Second, rate))
		if len(*got) != 1 {
			t.Fatalf("%q: want one forced cut at 8 s, got %d", partial, len(*got))
		}
		if text := (*got)[0].Text; strings.HasSuffix(text, "。") || strings.HasSuffix(text, ".") {
			t.Fatalf("forced cut mid-sentence ends in a full stop: %q", text)
		}
	}
}

// A phrase starts when its speech does: after a commit, the silence until
// the next words is no part of them (11-15: a line said at 30 s started at
// the 9 s commit before it and sorted before the other side's reply).
func TestLivePhraseStartsAtSpeech(t *testing.T) {
	const rate = 16000
	ctx := context.Background()
	fs := &liveFakeStreamer{partial: " "} // nothing heard yet
	var got []Segment
	live := &Live{
		Clock:    (&tickingClock{t: time.Unix(0, 0)}).Now,
		Streamer: fs,
		Req:      asr.StreamRequest{SampleRate: rate},
		Speech:   NewSpeech(rate, levelModel{}),
		OnCommit: func(s Segment) { got = append(got, s) },
	}
	if err := live.Open(ctx); err != nil {
		t.Fatal(err)
	}
	push := func(pcm []byte) {
		for off := 0; off < len(pcm); off += rate / 10 * 2 {
			if err := live.Push(ctx, pcm[off:min(off+rate/10*2, len(pcm))]); err != nil {
				t.Fatal(err)
			}
		}
	}
	say := func(text string) {
		st := fs.streams[0]
		st.mu.Lock()
		st.partial = text
		st.mu.Unlock()
	}
	push(silencePCM(2*time.Second, rate))
	say("First.")
	push(speechPCM(2*time.Second, rate))
	push(silencePCM(5*time.Second, rate))
	say("First. Second.")
	push(speechPCM(2*time.Second, rate))
	push(silencePCM(time.Second, rate))
	if len(got) != 2 {
		t.Fatalf("%d commits, want 2: %+v", len(got), got)
	}
	for i, want := range []time.Duration{2 * time.Second, 9 * time.Second} {
		if s := got[i].Start; s < want-300*time.Millisecond || s > want {
			t.Errorf("phrase %d (%q) starts at %v, want its speech at %v", i+1, got[i].Text, s, want)
		}
	}
}

// What the model writes for silence is no line (11-15: "在" on a quiet
// system track); the same word said is one.
func TestLiveDropsWordsForSilence(t *testing.T) {
	const rate = 16000
	for _, tc := range []struct {
		name  string
		audio []byte
		want  int
	}{
		{"silence", silencePCM(3*time.Second, rate), 0},
		{"said", speechPCM(3*time.Second, rate), 1},
	} {
		ctx := context.Background()
		fs := &liveFakeStreamer{partial: "在"}
		var got []Segment
		live := &Live{
			Clock:    (&tickingClock{t: time.Unix(0, 0)}).Now,
			Streamer: fs,
			Req:      asr.StreamRequest{SampleRate: rate},
			Speech:   NewSpeech(rate, levelModel{}),
			OnCommit: func(s Segment) { got = append(got, s) },
		}
		if err := live.Open(ctx); err != nil {
			t.Fatal(err)
		}
		if err := live.Push(ctx, tc.audio); err != nil {
			t.Fatal(err)
		}
		if text := live.LiveText(); (text != "") != (tc.want > 0) {
			t.Errorf("%s: live preview %q, want speech present %v", tc.name, text, tc.want > 0)
		}
		if err := live.Finish(ctx); err != nil {
			t.Fatal(err)
		}
		if len(got) != tc.want {
			t.Errorf("%s: %d lines %+v, want %d", tc.name, len(got), got, tc.want)
		}
	}
}

type fixedProbModel struct{ prob float64 }

func (m *fixedProbModel) Feed([]byte) ([]float64, error) { return []float64{m.prob}, nil }
func (m *fixedProbModel) Chunk() int                     { return 160 }
func (m *fixedProbModel) Threshold() float64             { return 0.5 }
func (m *fixedProbModel) Close()                         {}

// #4683: with neural VAD active, long fabricated text (songwriter credits or
// gibberish > 12 runes) during silence or noise is dropped, while real speech
// whose partial arrives after the speaker paused is still committed.
func TestLiveDropsLongHallucinationWhenModelHearsNoSpeech(t *testing.T) {
	const rate = 16000
	ctx := context.Background()

	t.Run("long hallucination on noise is dropped", func(t *testing.T) {
		fs := &liveFakeStreamer{partial: "Subtitles by the Amara.org community"}
		var got []Segment
		live := &Live{
			Clock:    (&tickingClock{t: time.Unix(0, 0)}).Now,
			Streamer: fs,
			Req:      asr.StreamRequest{SampleRate: rate},
			Speech:   NewSpeech(rate, &fixedProbModel{prob: 0.05}),
			OnCommit: func(s Segment) { got = append(got, s) },
		}
		if err := live.Open(ctx); err != nil {
			t.Fatal(err)
		}
		if err := live.Push(ctx, speechPCM(3*time.Second, rate)); err != nil {
			t.Fatal(err)
		}
		if err := live.Finish(ctx); err != nil {
			t.Fatal(err)
		}
		if len(got) != 0 {
			t.Fatalf("hallucination committed despite Silero silence: %+v", got)
		}
	})

	t.Run("delayed partial after real speech is kept", func(t *testing.T) {
		fs := &liveFakeStreamer{partial: " "}
		vadStream := &fixedProbModel{prob: 0.9}
		var got []Segment
		live := &Live{
			Clock:    (&tickingClock{t: time.Unix(0, 0)}).Now,
			Streamer: fs,
			Req:      asr.StreamRequest{SampleRate: rate},
			Speech:   NewSpeech(rate, vadStream),
			OnCommit: func(s Segment) { got = append(got, s) },
		}
		if err := live.Open(ctx); err != nil {
			t.Fatal(err)
		}
		// User speaks for 1 s while ASR has not emitted a partial yet.
		if err := live.Push(ctx, speechPCM(time.Second, rate)); err != nil {
			t.Fatal(err)
		}
		// User stops; 300 ms later the slower model delivers the partial.
		vadStream.prob = 0.05
		if err := live.Push(ctx, silencePCM(300*time.Millisecond, rate)); err != nil {
			t.Fatal(err)
		}
		fs.streams[0].mu.Lock()
		fs.streams[0].partial = "Quiet speech that arrived after the pause."
		fs.streams[0].mu.Unlock()
		if err := live.Push(ctx, silencePCM(time.Second, rate)); err != nil {
			t.Fatal(err)
		}
		if len(got) != 1 || got[0].Text != "Quiet speech that arrived after the pause." {
			t.Fatalf("delayed speech partial dropped: %+v", got)
		}
		if got[0].Start > 100*time.Millisecond {
			t.Fatalf("phrase start %v shifted past the real speech", got[0].Start)
		}
	})
}

// A VAD-positive blip that yields no partial (a cough, laugh, or click),
// followed by long silence and then a real phrase, must not pin phraseStart
// at the blip or force an early 8 s cut.
func TestLiveBlipDoesNotPinPhraseStart(t *testing.T) {
	const rate = 16000
	ctx := context.Background()
	fs := &liveFakeStreamer{partial: " "}
	vadStream := &fixedProbModel{prob: 0.9}
	var got []Segment
	live := &Live{
		Clock:    (&tickingClock{t: time.Unix(0, 0)}).Now,
		Streamer: fs,
		Req:      asr.StreamRequest{SampleRate: rate},
		Speech:   NewSpeech(rate, vadStream),
		OnCommit: func(s Segment) { got = append(got, s) },
	}
	if err := live.Open(ctx); err != nil {
		t.Fatal(err)
	}
	if err := live.Push(ctx, speechPCM(200*time.Millisecond, rate)); err != nil {
		t.Fatal(err)
	}
	vadStream.prob = 0.05
	for i := 0; i < 20; i++ {
		if err := live.Push(ctx, silencePCM(time.Second, rate)); err != nil {
			t.Fatal(err)
		}
	}
	vadStream.prob = 0.9
	if err := live.Push(ctx, speechPCM(500*time.Millisecond, rate)); err != nil {
		t.Fatal(err)
	}
	fs.streams[0].mu.Lock()
	fs.streams[0].partial = "The reply"
	fs.streams[0].mu.Unlock()
	if err := live.Push(ctx, speechPCM(500*time.Millisecond, rate)); err != nil {
		t.Fatal(err)
	}
	vadStream.prob = 0.05
	if err := live.Push(ctx, silencePCM(2*time.Second, rate)); err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Text != "The reply" || got[0].Start < 19*time.Second {
		t.Fatalf("phrase start pinned at the blip: %+v", got)
	}
}

// VAD-positive blips with no text every 1.5 s (typing, background music), then
// a real phrase, must follow the latest speech onset instead of pinning at 0 s.
func TestRepeatedBlipsDoNotPinPhraseStart(t *testing.T) {
	const rate = 16000
	ctx := context.Background()
	fs := &liveFakeStreamer{partial: " "}
	vadStream := &fixedProbModel{prob: 0.05}
	var got []Segment
	live := &Live{
		Clock:    (&tickingClock{t: time.Unix(0, 0)}).Now,
		Streamer: fs,
		Req:      asr.StreamRequest{SampleRate: rate},
		Speech:   NewSpeech(rate, vadStream),
		OnCommit: func(s Segment) { got = append(got, s) },
	}
	if err := live.Open(ctx); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 14; i++ { // 14 x 1.5 s = 21 s
		vadStream.prob = 0.9
		if err := live.Push(ctx, speechPCM(200*time.Millisecond, rate)); err != nil {
			t.Fatal(err)
		}
		vadStream.prob = 0.05
		for j := 0; j < 13; j++ {
			if err := live.Push(ctx, silencePCM(100*time.Millisecond, rate)); err != nil {
				t.Fatal(err)
			}
		}
	}
	vadStream.prob = 0.9
	if err := live.Push(ctx, speechPCM(500*time.Millisecond, rate)); err != nil {
		t.Fatal(err)
	}
	fs.streams[0].mu.Lock()
	fs.streams[0].partial = "The reply"
	fs.streams[0].mu.Unlock()
	if err := live.Push(ctx, speechPCM(500*time.Millisecond, rate)); err != nil {
		t.Fatal(err)
	}
	vadStream.prob = 0.05
	if err := live.Push(ctx, silencePCM(2*time.Second, rate)); err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Text != "The reply" || got[0].Start < 19*time.Second {
		t.Fatalf("phrase start pinned at the first blip: %+v", got)
	}
}

func piece(text string, covered time.Duration) asr.Event {
	return asr.Event{Kind: asr.EventPiece, Text: text, Result: asr.Result{Duration: covered}}
}

// TestLivePieceLines: the stream's pieces become lines over the audio each
// covers, and its Final's rest the line up to where its audio ends; the
// next stream's lines start there, and a looping stream's rest is left out.
func TestLivePieceLines(t *testing.T) {
	fs := &liveFakeStreamer{}
	var got []Segment
	live := Live{Clock: time.Now, Streamer: fs, Req: asr.StreamRequest{SampleRate: 16000}, Source: SourceMic,
		OnPiece: func(s Segment) { got = append(got, s) }}
	ctx := context.Background()
	if err := live.Open(ctx); err != nil {
		t.Fatal(err)
	}
	// Each piece comes after the speech it covers: words over silence make no line.
	if err := live.Push(ctx, speechPCM(30*time.Second, 16000)); err != nil {
		t.Fatal(err)
	}
	fs.streams[0].events <- piece("one", 20*time.Second)
	fs.streams[0].events <- piece("one two", 28*time.Second)
	fs.streams[0].final = "one two three"
	if err := live.rotate(ctx, false, true); err != nil {
		t.Fatal(err)
	}
	if err := live.Push(ctx, speechPCM(10*time.Second, 16000)); err != nil {
		t.Fatal(err)
	}
	fs.streams[1].events <- piece("four", 10*time.Second)
	fs.streams[1].final = "four five"
	if err := live.rotate(ctx, true, false); err != nil { // it looped
		t.Fatal(err)
	}
	s := time.Second
	want := []Segment{{Start: 0, End: 20 * s, Text: "one"}, {Start: 20 * s, End: 28 * s, Text: "two"},
		{Start: 28 * s, End: 30 * s, Text: "three"}, {Start: 30 * s, End: 40 * s, Text: "four"}}
	if len(got) != len(want) {
		t.Fatalf("lines %+v, want %+v", got, want)
	}
	for i, w := range want {
		if g := got[i]; g.Start != w.Start || g.End != w.End || g.Text != w.Text || g.Source != SourceMic || !g.Final {
			t.Errorf("line %d: %+v, want %+v", i, g, w)
		}
	}
}

// TestLivePieceOverSilenceHasNoWords: a piece whose words came while the
// speech model heard no one (#4683) goes on as an empty piece, as emit
// drops such a phrase, and makes no line.
func TestLivePieceOverSilenceHasNoWords(t *testing.T) {
	const rate = 16000
	fs := &liveFakeStreamer{}
	var got []Segment
	live := Live{Clock: time.Now, Streamer: fs, Req: asr.StreamRequest{SampleRate: rate}, Source: SourceMic,
		Speech: NewSpeech(rate, &fixedProbModel{prob: 0.05}), OnPiece: func(s Segment) { got = append(got, s) }}
	ctx := context.Background()
	if err := live.Open(ctx); err != nil {
		t.Fatal(err)
	}
	fs.streams[0].events <- piece("Thanks for watching", 3*time.Second)
	if err := live.Push(ctx, speechPCM(4*time.Second, rate)); err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Text != "" || got[0].End != 3*time.Second {
		t.Fatalf("pieces %+v, want one empty piece to 3 s", got)
	}
}

// TestLiveKeepStream: a stream that numbers its speakers (KeepStream) is
// not reopened after ten minutes, nor while speech gets no partials.
func TestLiveKeepStream(t *testing.T) {
	fs := &liveFakeStreamer{}
	clk := &tickingClock{t: time.Unix(0, 0)}
	live := Live{Clock: clk.Now, Streamer: fs, Req: asr.StreamRequest{SampleRate: 16000}, Speech: NewSpeech(16000, nil), KeepStream: true}
	ctx := context.Background()
	if err := live.Open(ctx); err != nil {
		t.Fatal(err)
	}
	for range 660 {
		clk.advance(time.Second)
		if err := live.Push(ctx, speechPCM(time.Second, 16000)); err != nil {
			t.Fatal(err)
		}
	}
	clk.advance(stalePartialLive + time.Second)
	live.gotPartial = false
	if err := live.Push(ctx, speechPCM(time.Second, 16000)); err != nil {
		t.Fatal(err)
	}
	if err := live.Push(ctx, silencePCM(time.Second, 16000)); err != nil {
		t.Fatal(err)
	}
	if n := len(fs.streams); n != 1 {
		t.Fatalf("streams %d, want the first kept", n)
	}
}

// endingStreamer opens streams that say nothing until told; end ends one by
// itself, as when voxtnew-ane exits.
type endingStreamer struct {
	streams   []chan asr.Event
	failOpens int  // Opens that fail next
	broken    bool // Send fails, as on a pipe to a process that exited
}

func (f *endingStreamer) Caps() asr.Caps { return asr.Caps{Stream: true} }

func (f *endingStreamer) Open(context.Context, asr.StreamRequest) (asr.Stream, error) {
	if f.failOpens > 0 {
		f.failOpens--
		return nil, &asr.Error{Kind: asr.KindServer, Detail: "exited"}
	}
	ch := make(chan asr.Event, 4)
	f.streams = append(f.streams, ch)
	return endingStream{ch, f}, nil
}

func (f *endingStreamer) end(i int) { f.streams[i] <- asr.Event{Kind: asr.EventError} }

type endingStream struct {
	ch chan asr.Event
	f  *endingStreamer
}

func (s endingStream) Send([]byte) error {
	if s.f.broken {
		return &asr.Error{Kind: asr.KindServer, Detail: "broken pipe"}
	}
	return nil
}

func (s endingStream) Finish() error            { close(s.ch); return nil }
func (s endingStream) Close()                   {}
func (s endingStream) Events() <-chan asr.Event { return s.ch }

// TestLiveReopensAKeptStreamThatEnded: a merged stream that ends by itself
// (or whose Send fails) is reopened, after a second, then after twice as long
// while the new ones end, or fail to open, before saying anything; meanwhile
// the audio's time passes, so the new stream starts where it is.
func TestLiveReopensAKeptStreamThatEnded(t *testing.T) {
	ctx := context.Background()
	now := time.Unix(1_700_000_000, 0)
	f := &endingStreamer{}
	l := &Live{Clock: func() time.Time { return now }, Streamer: f, KeepStream: true, PieceCommits: true}
	if err := l.Open(ctx); err != nil {
		t.Fatal(err)
	}
	chunk := 100 * time.Millisecond
	push := func(wait time.Duration) {
		now = now.Add(wait)
		if err := l.Push(ctx, speechPCM(chunk, asr.SampleRate)); err != nil {
			t.Fatal(err)
		}
	}
	expect := func(streams int, at time.Duration) {
		t.Helper()
		if len(f.streams) != streams || l.timeline != at {
			t.Fatalf("%d streams at %v, want %d at %v", len(f.streams), l.timeline, streams, at)
		}
	}
	f.end(0)
	push(0)
	push(0)
	expect(1, 2*chunk)
	push(time.Second)
	expect(2, 3*chunk)
	if l.streamAt != 2*chunk {
		t.Fatalf("the reopened stream starts at %v, want %v", l.streamAt, 2*chunk)
	}
	f.end(1)
	push(0)
	push(time.Second)
	expect(2, 5*chunk)
	push(time.Second)
	expect(3, 6*chunk)
	f.streams[2] <- asr.Event{Kind: asr.EventPiece, Text: "hello", Result: asr.Result{Duration: chunk}}
	f.end(2)
	push(0)
	push(time.Second)
	expect(4, 8*chunk)
	f.failOpens = 1
	f.end(3)
	push(0)
	push(2 * time.Second) // the Open fails: 4 s to the next
	push(2 * time.Second)
	expect(4, 11*chunk)
	push(2 * time.Second)
	expect(5, 12*chunk)
	f.broken = true
	push(0)
	if l.stream != nil {
		t.Fatal("a stream whose Send fails is kept")
	}
	expect(5, 13*chunk)
}

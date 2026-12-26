package meeting

import (
	"context"
	"fmt"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

// 12-16: captions had their own Start button and their own bar. They are
// one meeting's other view: the card turns them on mid-meeting (the phrase
// limit reaching tracks already running) and off, when the transcript
// translates as it did before.
func TestCaptionsTurnOnAndOffMidMeeting(t *testing.T) {
	ctx := t.Context()
	m := captionsManager(t)
	id, err := m.Start(ctx, StartRequest{Mode: ModeRecording})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Finish(ctx, id)
	if m.currentCaptionLimit() != 0 || m.Current().Presenting {
		t.Fatal("a meeting started as captions")
	}
	if err := m.SetTranslate(id, "zh-Hans", ""); err != nil {
		t.Fatal(err)
	}
	if err := m.SetMode(ctx, id, ModeCaptions); err != nil {
		t.Fatal(err)
	}
	if s := m.Current(); !s.Presenting || s.Translate != "zh-Hans" || m.currentCaptionLimit() != 3*time.Second {
		t.Fatalf("captions on: %+v, limit %v", s, m.currentCaptionLimit())
	}
	published := make(chan Snapshot, 4)
	m.Subscribe(func(s Snapshot) {
		if len(s.Captions) > 0 {
			published <- s
		}
	})
	m.mu.Lock()
	m.queueCaption(Segment{ID: "1", Text: "hello"})
	m.mu.Unlock()
	select {
	case s := <-published:
		if s.Captions[0].Translation != "你好" {
			t.Fatalf("caption %+v", s.Captions[0])
		}
	case <-time.After(3 * time.Second):
		t.Fatal("no caption after turning captions on")
	}
	if err := m.SetMode(ctx, id, ModeMeeting); err != nil {
		t.Fatal(err)
	}
	m.mu.Lock()
	captions, translator := m.captions, m.translator
	m.mu.Unlock()
	if s := m.Current(); s.Presenting || s.Translate != "zh-Hans" || captions != nil || translator == nil || m.currentCaptionLimit() != 0 {
		t.Fatalf("captions off: %+v, limit %v, translator %v", s, m.currentCaptionLimit(), translator != nil)
	}
}

// A stream already running takes the caption limit the card turns on, and
// with it the captions' reopening of a stream that ended.
func TestLiveTakesTheCaptionLimitNow(t *testing.T) {
	fs := &liveFakeStreamer{}
	clk := &tickingClock{t: time.Unix(0, 0)}
	var limit time.Duration
	live := Live{Clock: clk.Now, Streamer: fs, Req: asr.StreamRequest{SampleRate: 16000, Lang: "en"}, Speech: NewSpeech(16000, nil),
		LimitNow: func() time.Duration { return limit }}
	ctx := context.Background()
	if err := live.Open(ctx); err != nil {
		t.Fatal(err)
	}
	for _, want := range []time.Duration{3 * time.Second, 0} {
		limit = want
		if err := live.Push(ctx, speechPCM(100*time.Millisecond, 16000)); err != nil {
			t.Fatal(err)
		}
		if live.committer.captionLimit != want {
			t.Fatalf("limit %v: committer %v", want, live.committer.captionLimit)
		}
	}
}

// lineChat translates each line of the prompt's body as "译:" + the line;
// with gate set, each reply waits for it to close (asked, when set, hears
// each request first).
type lineChat struct{ asked, gate chan struct{} }

func (c lineChat) Chat(_ context.Context, req llm.Request) (llm.Response, error) {
	if c.asked != nil {
		c.asked <- struct{}{}
	}
	if c.gate != nil {
		<-c.gate
	}
	// The lines are the last message: a dictionary's glossary comes before it.
	body := strings.TrimSpace(strings.TrimSuffix(strings.TrimPrefix(req.Messages[len(req.Messages)-1].Content, "<input>"), "</input>"))
	var out []string
	for _, line := range strings.Split(body, "\n") {
		out = append(out, "译:"+line)
	}
	return llm.Response{Text: strings.Join(out, "\n")}, nil
}

// 12-16: Live translation picked after Subtitles (or late in a meeting)
// translated only the lines that came after; the card read half its lines
// untranslated. Then (review, 12-16) 80 lines went through the nine-batch
// queue and the oldest were evicted. Every line shown is translated.
func TestLiveTranslationTranslatesTheLinesShown(t *testing.T) {
	m, _, _ := correctFixture(t)
	gate := make(chan struct{})
	m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return lineChat{gate: gate}, nil }
	m.mu.Lock()
	m.id = "m"
	m.initTranslator()
	m.mu.Unlock()
	const n = 80
	for i := range n {
		m.commitSegment(Segment{Source: SourceSystem, Start: time.Duration(i) * time.Second, Text: fmt.Sprintf("line %d", i)}, nil)
	}
	m.segWrites.Wait()
	all := make(chan struct{})
	m.Subscribe(func(s Snapshot) {
		done := 0
		for _, seg := range s.Segments {
			if seg.Translation != "" {
				done++
			}
		}
		if done == n {
			select {
			case all <- struct{}{}:
			default:
			}
		}
	})
	if err := m.SetTranslate("m", "zh-Hans", ""); err != nil {
		t.Fatal(err)
	}
	close(gate)
	select {
	case <-all:
	case <-time.After(5 * time.Second):
		done := 0
		for _, seg := range m.Current().Segments {
			if seg.Translation != "" {
				done++
			}
		}
		t.Fatalf("%d of %d lines shown were translated", done, n)
	}
}

// Review, 12-16: a discarded meeting's late reply landed on the next
// meeting's line, and a late Japanese reply overwrote a newer French one.
// A reply from before a reset, a new target or a new translator is dropped.
func TestStaleTranslationIsDropped(t *testing.T) {
	m, _, _ := correctFixture(t)
	m.commitSegment(Segment{Source: SourceSystem, Text: "one"}, nil)
	m.segWrites.Wait()
	m.mu.Lock()
	m.initTranslator()
	old := m.translator
	gen := old.Gen()
	m.initTranslator() // the next meeting resets the same translator
	m.mu.Unlock()
	m.applyTranslation(old, gen, 0, "A's reply")
	m.mu.Lock()
	m.translator = nil
	m.initTranslator() // or makes a new one
	m.mu.Unlock()
	m.applyTranslation(old, old.Gen(), 0, "A's reply")
	if got := m.Current().Segments[0].Translation; got != "" {
		t.Fatalf("a stale reply showed: %q", got)
	}
}

// The translator hands each reply the generation it was asked in: a new
// target while a request runs makes that reply stale.
func TestLiveTranslatorTagsRepliesWithTheirGeneration(t *testing.T) {
	asked, gate := make(chan struct{}), make(chan struct{})
	got := make(chan bool, 1)
	tr := &LiveTranslator{Chat: lineChat{asked: asked, gate: gate}, Target: "ja"}
	tr.OnDone = func(gen uint64, _ int, _ string) { got <- gen == tr.Gen() }
	tr.Enqueue([]Segment{{StoreIdx: 0, Text: "hello"}})
	<-asked
	tr.SetTarget("fr", "", nil)
	close(gate)
	if current := <-got; current {
		t.Fatal("a reply asked in Japanese passed as current after the target became French")
	}
}

// captionsManager is a manager whose language model captions every phrase
// as Hello / 你好.
func captionsManager(t *testing.T) *Manager {
	t.Helper()
	db, err := sqlitestore.Open(t.Context(), filepath.Join(t.TempDir(), "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	chat := captionChat(func(context.Context, llm.Request) (llm.Response, error) {
		return llm.Response{Text: "你好"}, nil
	})
	return NewManager(Config{Mic: &idleMic{}, System: &idleMic{}, Store: db.Meetings(), Dir: t.TempDir(),
		LLM:       func(context.Context, string) (SummaryChat, error) { return chat, nil },
		Settings:  func() settings.Meeting { return settings.Meeting{NoAutoSummary: true} },
		Privacy:   func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
		FreeSpace: func(string) (int64, error) { return diskMinStartBytes + 1, nil }})
}

// Review, 12-16: a meeting that ended in Subtitles after translating to
// Japanese left Japanese behind; the next, started in French Subtitles,
// went back to Japanese when it left them. It goes back to no translation.
func TestLeavingCaptionsForgetsTheLastMeetingsLanguage(t *testing.T) {
	ctx := t.Context()
	m := captionsManager(t)
	a, err := m.Start(ctx, StartRequest{Mode: ModeRecording})
	if err != nil {
		t.Fatal(err)
	}
	if err := m.SetTranslate(a, "ja", ""); err != nil {
		t.Fatal(err)
	}
	if err := m.SetMode(ctx, a, ModeCaptions); err != nil {
		t.Fatal(err)
	}
	m.Finish(ctx, a)
	b, err := m.Start(ctx, StartRequest{Mode: ModeRecording, CaptionTarget: "fr"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Finish(ctx, b)
	if err := m.SetMode(ctx, b, ModeRecording); err != nil {
		t.Fatal(err)
	}
	if got := m.Current().Translate; got != "" {
		t.Fatalf("meeting B left Subtitles translating to %q", got)
	}
}

func TestTranslationOffDuringSegmentInsert(t *testing.T) {
	m, repo, _ := correctFixture(t)
	mt, _, err := repo.Meeting(t.Context(), "m")
	if err != nil {
		t.Fatal(err)
	}
	held := &heldSpeakerInsert{Meetings: repo, started: make(chan struct{}), resume: make(chan struct{})}
	m.cfg.Store = held
	m.id, m.seq = "m", mt.Seq
	gate := make(chan struct{})
	defer close(gate)
	m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return lineChat{gate: gate}, nil }
	m.initTranslator()
	if err := m.SetTranslate("m", "ja", ""); err != nil {
		t.Fatal(err)
	}
	m.commitSegment(Segment{Source: SourceSystem, Text: "Test the delayed insert."}, nil)
	<-held.started
	err = m.SetTranslate("m", "", "")
	close(held.resume)
	m.segWrites.Wait()
	if err != nil {
		t.Fatal(err)
	}
	tr := m.translator
	tr.mu.Lock()
	defer tr.mu.Unlock()
	if tr.busy {
		t.Fatal("late insert started a translation after switch-off")
	}
}

// Subtitles open with the last line said: translated at once when the
// transcript already is, in that language; else as heard, until it is.
func TestCaptionsOpenWithTheLastLine(t *testing.T) {
	for _, before := range []string{"zh-Hans", "ja"} {
		ctx := t.Context()
		m := captionsManager(t)
		id, err := m.Start(ctx, StartRequest{Mode: ModeRecording})
		if err != nil {
			t.Fatal(err)
		}
		defer m.Finish(ctx, id)
		m.mu.Lock()
		m.snap.Translate = before
		m.snap.Segments = []Segment{{ID: "a", Text: "First."}, {ID: "b", Text: "Hello.", Translation: "x"}, {ID: "c", Text: " "}}
		m.mu.Unlock()
		snaps := make(chan Snapshot, 8)
		m.Subscribe(func(s Snapshot) {
			if len(s.Captions) > 0 {
				snaps <- s
			}
		})
		if err := m.SetTranslate(id, "zh-Hans", ""); err != nil {
			t.Fatal(err)
		}
		if err := m.SetMode(ctx, id, ModeCaptions); err != nil {
			t.Fatal(err)
		}
		for want := "x"; ; {
			if before == "ja" {
				want = "你好"
			}
			select {
			case s := <-snaps:
				c := s.Captions[0]
				if len(s.Captions) != 1 || c.ID != "b" || c.Translation == "" && c.Text != "Hello." {
					t.Fatalf("%s: %+v", before, s.Captions)
				}
				if c.Translation == "" {
					continue
				}
				if c.Translation != want {
					t.Fatalf("%s: %+v", before, c)
				}
			case <-time.After(3 * time.Second):
				t.Fatalf("%s: no translation", before)
			}
			break
		}
	}
}

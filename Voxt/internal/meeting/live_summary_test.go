package meeting

import (
	"cmp"
	"context"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// promptChat answers every summary request with the same summary and
// keeps the prompts.
type promptChat struct {
	mu      sync.Mutex
	prompts []string
}

func (p *promptChat) Chat(_ context.Context, req llm.Request) (llm.Response, error) {
	p.mu.Lock()
	p.prompts = append(p.prompts, req.Messages[len(req.Messages)-1].Content)
	p.mu.Unlock()
	return llm.Response{Text: `{"transcript_summary":{"title":"T","content":"S"},"todo_list":[]}`}, nil
}

func (p *promptChat) asking(text string) int {
	p.mu.Lock()
	defer p.mu.Unlock()
	n := 0
	for _, q := range p.prompts {
		if strings.Contains(q, text) {
			n++
		}
	}
	return n
}

// TestSummaryWhileRecording: the first window of settled, corrected lines
// is summarised while the meeting records, and the summary after it asks
// only for the lines after that window; a final line inside the window
// it did not summarise sends the whole transcript again.
func TestSummaryWhileRecording(t *testing.T) {
	for _, c := range []struct {
		name  string
		extra bool
		want  int // requests that read line 0
	}{{"kept", false, 1}, {"final differs", true, 2}} {
		t.Run(c.name, func(t *testing.T) {
			text := func(i int) string { return fmt.Sprintf("line %d %s", i, strings.Repeat("x", 50)) }
			var rows []store.MeetingSegment
			var live []Segment
			fixed := map[string]string{}
			for i := range 6 {
				rows = append(rows, store.MeetingSegment{Idx: i, Source: store.SegmentMic, Speaker: "me", StartMS: int64(i) * 1000, EndMS: int64(i)*1000 + 500, Text: text(i), Final: true})
				if i < 4 {
					live = append(live, Segment{Source: SourceMic, Start: time.Duration(i) * time.Second, End: time.Duration(i)*time.Second + 500*time.Millisecond, Text: text(i)})
					fixed[text(i)] = text(i)
				}
			}
			if c.extra {
				rows = append(rows, store.MeetingSegment{Idx: 6, Source: store.SegmentMic, Speaker: "me", StartMS: 1500, EndMS: 1800, Text: "an extra line", Final: true})
			}
			m, _, _ := correctFixture(t, rows...)
			chat := &promptChat{}
			m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return chat, nil }
			// A window is three lines of five words ("Me", "：", "line", i, x…).
			m.cfg.Tuning = func() settings.MeetingTuning { return settings.MeetingTuning{SummaryWindowWords: 15} }
			l := &livePieces{meeting: "m", all: true, tracks: map[Source]*pieceTrack{SourceMic: {segs: live, done: rateSamples(10 * time.Second)}}}
			m.cfg.livePieces = l
			m.cfg.correctOverlap = &correctionOverlap{meeting: "m", fixed: fixed}
			ctx := context.Background()
			m.summariseSettled(ctx, l)
			l.wg.Wait()
			m.summariseSettled(ctx, l) // one line left: less than a window
			l.wg.Wait()
			if len(l.windows) != 1 || len(l.windows[0].keys) != 3 {
				t.Fatalf("%d windows while recording, want one of 3 lines", len(l.windows))
			}
			if err := m.GenerateMeetingSummary(ctx, "m"); err != nil {
				t.Fatal(err)
			}
			if got := chat.asking("line 0 "); got != c.want {
				t.Errorf("%d requests read line 0, want %d", got, c.want)
			}
			if chat.asking("line 5 ") != 1 {
				t.Error("the lines after the window were not summarised once")
			}
			// The lines after the window are the next turn of its conversation.
			if last := chat.prompts[len(chat.prompts)-1]; !c.extra && !strings.HasPrefix(last, summaryNext) {
				t.Error("the summary after the meeting did not follow the window's turn")
			}
		})
	}
}

// TestSummaryReadsTheMeetingInOrder: the summary reads both tracks' lines
// in the order they were said, not one track after the other as the
// store keeps them.
func TestSummaryReadsTheMeetingInOrder(t *testing.T) {
	m, _, _ := correctFixture(t,
		store.MeetingSegment{Idx: 0, Source: store.SegmentMic, Speaker: "me", StartMS: 0, EndMS: 900, Text: "first question", Final: true},
		store.MeetingSegment{Idx: 1, Source: store.SegmentMic, Speaker: "me", StartMS: 2000, EndMS: 2900, Text: "second question", Final: true},
		store.MeetingSegment{Idx: 2, Source: store.SegmentSystem, StartMS: 1000, EndMS: 1900, Text: "first answer", Final: true})
	chat := &promptChat{}
	m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return chat, nil }
	if err := m.GenerateMeetingSummary(context.Background(), "m"); err != nil {
		t.Fatal(err)
	}
	q := chat.prompts[0]
	if a, b, c := strings.Index(q, "first question"), strings.Index(q, "first answer"), strings.Index(q, "second question"); a < 0 || !(a < b && b < c) {
		t.Errorf("the summary read the lines out of order:\n%s", q)
	}
}

// turnsChat answers each summary request with the summary so far,
// numbered, and keeps the requests.
type turnsChat struct {
	mu   sync.Mutex
	reqs []llm.Request
	fail func(llm.Request) bool // nil: none fails
	why  string                 // the 400's text; "": a context-length one
}

func (c *turnsChat) Chat(_ context.Context, req llm.Request) (llm.Response, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.reqs = append(c.reqs, req)
	if c.fail != nil && c.fail(req) {
		return llm.Response{}, llm.HTTPError("p", "m", 400, cmp.Or(c.why, "maximum context length exceeded"), 0)
	}
	return llm.Response{Text: fmt.Sprintf(`{"transcript_summary":{"title":"T","content":"so far %d"},"todo_list":[]}`, len(c.reqs))}, nil
}

// TestSummaryWindowsAsTurns: a transcript longer than a window is
// summarised window after window as turns of one conversation, as a
// dictation's pieces are cleaned up; each answer is the summary so far
// and the last one is the summary, with no joining round. Summarising
// each window on its own joins them in a last request.
func TestSummaryWindowsAsTurns(t *testing.T) {
	for _, separate := range []bool{false, true} {
		var rows []store.MeetingSegment
		for i := range 6 {
			rows = append(rows, store.MeetingSegment{Idx: i, Source: store.SegmentMic, Speaker: "me", StartMS: int64(i) * 1000, EndMS: int64(i)*1000 + 500, Text: fmt.Sprintf("line %d %s", i, strings.Repeat("x", 50)), Final: true})
		}
		m, repo, _ := correctFixture(t, rows...)
		chat := &turnsChat{}
		m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return chat, nil }
		m.cfg.Tuning = func() settings.MeetingTuning {
			return settings.MeetingTuning{SummaryWindowWords: 15, SummarySeparate: separate}
		}
		ctx := context.Background()
		if err := m.GenerateMeetingSummary(ctx, "m"); err != nil {
			t.Fatal(err)
		}
		var got []int
		for _, req := range chat.reqs {
			got = append(got, len(req.Messages))
		}
		mt, _, _ := repo.Meeting(ctx, "m")
		if separate {
			if len(got) != 3 || got[0] != 1 || got[2] != 1 {
				t.Errorf("separate: messages per request %v, want two windows and a join of one message each", got)
			}
			continue
		}
		if len(got) != 2 || got[0] != 1 || got[1] != 3 {
			t.Fatalf("messages per request %v, want [1 3]", got)
		}
		turn := chat.reqs[1].Messages
		if turn[1].Role != llm.Assistant || !strings.Contains(turn[1].Content, "so far 1") || !strings.HasPrefix(turn[2].Content, summaryNext) {
			t.Errorf("the second window is not the next turn: %+v", turn)
		}
		if !strings.Contains(fmt.Sprint(mt.Summary), "so far 2") {
			t.Errorf("the summary is not the last answer: %s", mt.Summary)
		}
	}
}

// TestSummaryAskedAhead: while the meeting records, the settled lines
// shorter than a window are summarised ahead of the end, as a dictation's
// head start; the summary after the meeting takes that answer when
// nothing was said since, and asks again when a line was.
func TestSummaryAskedAhead(t *testing.T) {
	for _, c := range []struct {
		name  string
		extra bool
		want  int // summary requests in all
	}{{"nothing said since", false, 1}, {"a line since", true, 2}} {
		t.Run(c.name, func(t *testing.T) {
			text := func(i int) string { return fmt.Sprintf("line %d", i) }
			var rows []store.MeetingSegment
			var live []Segment
			fixed := map[string]string{}
			for i := range 3 {
				rows = append(rows, store.MeetingSegment{Idx: i, Source: store.SegmentMic, Speaker: "me", StartMS: int64(i) * 1000, EndMS: int64(i)*1000 + 500, Text: text(i), Final: true})
				live = append(live, Segment{Source: SourceMic, Speaker: "me", Start: time.Duration(i) * time.Second, End: time.Duration(i)*time.Second + 500*time.Millisecond, Text: text(i)})
				fixed[text(i)] = text(i)
			}
			if c.extra {
				rows = append(rows, store.MeetingSegment{Idx: 3, Source: store.SegmentMic, Speaker: "me", StartMS: 3000, EndMS: 3500, Text: "said at the end", Final: true})
			}
			m, repo, _ := correctFixture(t, rows...)
			chat := &turnsChat{}
			m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return chat, nil }
			l := &livePieces{meeting: "m", all: true, tracks: map[Source]*pieceTrack{SourceMic: {segs: live, done: rateSamples(10 * time.Second)}}}
			m.cfg.livePieces = l
			m.cfg.correctOverlap = &correctionOverlap{meeting: "m", fixed: fixed}
			ctx := context.Background()
			m.summariseSettled(ctx, l)
			l.wg.Wait()
			if len(chat.reqs) != 1 {
				t.Fatalf("%d requests while recording, want the one asked ahead", len(chat.reqs))
			}
			if err := m.GenerateMeetingSummary(ctx, "m"); err != nil {
				t.Fatal(err)
			}
			if len(chat.reqs) != c.want {
				t.Errorf("%d summary requests, want %d", len(chat.reqs), c.want)
			}
			mt, _, _ := repo.Meeting(ctx, "m")
			if want := fmt.Sprintf("so far %d", c.want); !strings.Contains(mt.Summary, want) {
				t.Errorf("summary %s, want %q", mt.Summary, want)
			}
		})
	}
}

// TestSummaryAskedAheadAfterAWindow: once a window summarised while the
// meeting records lands, the settled lines after it are asked ahead at
// once, without waiting for another correction, and the summary at the
// end takes that answer.
func TestSummaryAskedAheadAfterAWindow(t *testing.T) {
	text := func(i int) string { return fmt.Sprintf("line %d", i) }
	var rows []store.MeetingSegment
	var live []Segment
	fixed := map[string]string{}
	for i := range 4 {
		rows = append(rows, store.MeetingSegment{Idx: i, Source: store.SegmentMic, Speaker: "me", StartMS: int64(i) * 1000, EndMS: int64(i)*1000 + 500, Text: text(i), Final: true})
		live = append(live, Segment{Source: SourceMic, Speaker: "me", Start: time.Duration(i) * time.Second, End: time.Duration(i)*time.Second + 500*time.Millisecond, Text: text(i)})
		fixed[text(i)] = text(i)
	}
	m, _, _ := correctFixture(t, rows...)
	chat := &turnsChat{}
	m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return chat, nil }
	// A window is three lines of four words ("Me", "：", "line", i).
	m.cfg.Tuning = func() settings.MeetingTuning { return settings.MeetingTuning{SummaryWindowWords: 12} }
	l := &livePieces{meeting: "m", all: true, tracks: map[Source]*pieceTrack{SourceMic: {segs: live, done: rateSamples(10 * time.Second)}}}
	m.cfg.livePieces = l
	m.cfg.correctOverlap = &correctionOverlap{meeting: "m", fixed: fixed}
	ctx := context.Background()
	m.summariseSettled(ctx, l)
	l.wg.Wait()
	if len(l.windows) != 1 || len(chat.reqs) != 2 {
		t.Fatalf("%d windows, %d requests while recording; want a window, then its last line asked ahead", len(l.windows), len(chat.reqs))
	}
	if err := m.GenerateMeetingSummary(ctx, "m"); err != nil {
		t.Fatal(err)
	}
	if len(chat.reqs) != 2 {
		t.Errorf("%d summary requests, want the two asked while recording", len(chat.reqs))
	}
}

// TestSummaryAskedAheadAtMostHeadAsks: the summary is asked ahead as
// often as a dictation's head start asks (clean.headAsks) between two
// windows, however many lines settle.
func TestSummaryAskedAheadAtMostHeadAsks(t *testing.T) {
	m, _, _ := correctFixture(t)
	chat := &turnsChat{}
	m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return chat, nil }
	m.cfg.Clean = func() settings.CleanTuning { return settings.CleanTuning{HeadAsks: 2} }
	track := &pieceTrack{done: rateSamples(10 * time.Second)}
	l := &livePieces{meeting: "m", all: true, tracks: map[Source]*pieceTrack{SourceMic: track}}
	m.cfg.livePieces = l
	o := &correctionOverlap{meeting: "m", fixed: map[string]string{}}
	m.cfg.correctOverlap = o
	var asked int // the log's lines for them, with their tokens: what asking ahead costs
	var logMu sync.Mutex
	m.cfg.Log = func(msg string) {
		logMu.Lock()
		defer logMu.Unlock()
		if strings.Contains(msg, "asked ahead") && strings.Contains(msg, " cached, ") {
			asked++
		}
	}
	for i := range 4 {
		text := fmt.Sprintf("line %d", i)
		track.segs = append(track.segs, Segment{Source: SourceMic, Speaker: "me", Start: time.Duration(i) * time.Second, End: time.Duration(i)*time.Second + 500*time.Millisecond, Text: text})
		o.fixed[text] = text
		m.summariseSettled(context.Background(), l)
		l.wg.Wait()
	}
	if len(chat.reqs) != 2 || asked != 2 {
		t.Errorf("%d summaries asked ahead, %d logged with their tokens; want 2", len(chat.reqs), asked)
	}
}

// summaryFixture is a meeting of n lines of five words, with summary
// windows of three lines.
func summaryFixture(t *testing.T, n int) (*Manager, store.Meetings, *turnsChat) {
	var rows []store.MeetingSegment
	for i := range n {
		rows = append(rows, store.MeetingSegment{Idx: i, Source: store.SegmentMic, Speaker: "me", StartMS: int64(i) * 1000, EndMS: int64(i)*1000 + 500, Text: fmt.Sprintf("line %d %s", i, strings.Repeat("x", 50)), Final: true})
	}
	m, repo, _ := correctFixture(t, rows...)
	chat := &turnsChat{}
	m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return chat, nil }
	m.cfg.Tuning = func() settings.MeetingTuning { return settings.MeetingTuning{SummaryWindowWords: 15} }
	return m, repo, chat
}

// TestSummaryTurnsCarryOnlyTheLast: each window after the first carries
// only the turn before it, whose answer sums up the meeting so far, so a
// request holds at most two windows however long the meeting.
func TestSummaryTurnsCarryOnlyTheLast(t *testing.T) {
	m, _, chat := summaryFixture(t, 12)
	if err := m.GenerateMeetingSummary(context.Background(), "m"); err != nil {
		t.Fatal(err)
	}
	var got []int
	for _, req := range chat.reqs {
		got = append(got, len(req.Messages))
	}
	if fmt.Sprint(got) != "[1 3 3 3]" {
		t.Errorf("messages per request %v, want [1 3 3 3]", got)
	}
	// Every window's ask carries the template's rules, not only the first.
	for i, req := range chat.reqs {
		if ask := req.Messages[len(req.Messages)-1].Content; !strings.Contains(ask, summarySpeakers) {
			t.Errorf("request %d asks without the instructions: %q", i, ask)
		}
	}
}

// TestSummaryFallsBackToWindows: when a window's turn does not fit the
// model's context, the meeting is still summarised, one window at a time
// and then joined, as it was before the turns. A provider that refuses
// the long request in words Voxt does not know as a context limit is
// treated the same. Another failure (TestCorrectAndSummarizeWarns: rate
// limited) is not asked again.
func TestSummaryFallsBackToWindows(t *testing.T) {
	for _, why := range []string{"", "prompt has 210000 tokens, over the 131072 allowed"} {
		m, repo, chat := summaryFixture(t, 6)
		chat.fail = func(req llm.Request) bool { return len(req.Messages) > 1 }
		chat.why = why
		ctx := context.Background()
		if err := m.GenerateMeetingSummary(ctx, "m"); err != nil {
			t.Fatalf("refused with %q: %v", why, err)
		}
		if mt, _, _ := repo.Meeting(ctx, "m"); !strings.Contains(mt.Summary, "so far") {
			t.Errorf("refused with %q, no summary: %q", why, mt.Summary)
		}
	}
}

// TestLiveWindowLosesAnEcho: a window summarised while the meeting
// recorded is not reused once a line it summarised is gone (an echo of
// the other track, dropped at the end): its summary has their words.
func TestLiveWindowLosesAnEcho(t *testing.T) {
	m, _, _ := correctFixture(t)
	line := func(i int, src Source) Segment {
		return Segment{Source: src, Speaker: "me", Start: time.Duration(i) * time.Second, End: time.Duration(i)*time.Second + 500*time.Millisecond, Text: fmt.Sprintf("line %d", i)}
	}
	kept, echo := line(0, SourceMic), line(1, SourceMic)
	l := &livePieces{meeting: "m", windows: []summaryWindow{{keys: map[lineKey]bool{keyOf(kept): true, keyOf(echo): true}, output: "S"}}}
	m.cfg.livePieces = l
	if got, _ := m.liveWindows("m", []Segment{kept, echo}); len(got) != 1 {
		t.Fatalf("%d windows with every line there, want 1", len(got))
	}
	if got, _ := m.liveWindows("m", []Segment{kept}); len(got) != 0 {
		t.Errorf("%d windows after the echo went, want 0", len(got))
	}
}

// TestBackToBackMeetingsKeepTheirWork: a meeting that starts while the
// one before finishes takes the slots, the one before keeps its own work,
// and clearing it leaves the new meeting's.
func TestBackToBackMeetingsKeepTheirWork(t *testing.T) {
	m, _, _ := correctFixture(t)
	la, oa := &livePieces{meeting: "a"}, &correctionOverlap{meeting: "a"}
	lb, ob := &livePieces{meeting: "b"}, &correctionOverlap{meeting: "b"}
	la.ctx, la.cancel = context.WithCancel(context.Background())
	m.mu.Lock()
	m.setWork("a", la, oa)
	m.setWork("b", lb, ob)
	m.mu.Unlock()
	if m.piecesFor("a") != la || m.overlapFor("a") != oa || m.piecesFor("b") != lb || m.overlapFor("b") != ob {
		t.Fatal("a meeting lost its work to the next one")
	}
	m.dropLivePieces("a")
	m.dropCorrectOverlap("a")
	if m.piecesFor("a") != nil || m.overlapFor("a") != nil || m.piecesFor("b") != lb || m.overlapFor("b") != ob {
		t.Error("clearing the meeting before cleared the next one's work")
	}
}

// TestUnansweredLineSettles: a line whose correction failed settles as
// recognised, so the lines after it still reach the summary while the
// meeting records; the correction after it asks the line again.
func TestUnansweredLineSettles(t *testing.T) {
	m, _, _ := correctFixture(t)
	m.cfg.Tuning = func() settings.MeetingTuning { return settings.MeetingTuning{} }
	m.cfg.Clean = func() settings.CleanTuning { return settings.CleanTuning{PartWords: 4} }
	m.cfg.LLM = func(context.Context, string) (SummaryChat, error) {
		return &turnsChat{fail: func(llm.Request) bool { return true }}, nil
	}
	o := m.startCorrectOverlap("m")
	m.cfg.correctOverlap = o
	lines := []Segment{
		{Source: SourceMic, Start: 0, End: 500 * time.Millisecond, Text: "Box one"},
		{Source: SourceMic, Start: time.Second, End: 1500 * time.Millisecond, Text: "Box two"},
	}
	m.feedCorrection("m", lines)
	if fixed := o.take(); len(fixed) != 0 {
		t.Fatalf("corrected %v with every request failing", fixed)
	}
	l := &livePieces{meeting: "m", tracks: map[Source]*pieceTrack{SourceMic: {segs: lines, done: rateSamples(10 * time.Second)}}}
	if got := l.settled(o); len(got) != 2 || got[0].Text != "Box one" {
		t.Errorf("settled %v, want both lines as recognised", got)
	}
}

// TestEchoNotInWindow: a mic line that echoes the system track never
// settles into a window, so the window survives the echo's removal at
// the meeting's end; the system line and the mic's own words settle.
func TestEchoNotInWindow(t *testing.T) {
	said := "we ship the new build to every customer on friday"
	o := &correctionOverlap{meeting: "m", fixed: map[string]string{said: said, "my own words here": "my own words here"}}
	l := &livePieces{meeting: "m", tracks: map[Source]*pieceTrack{
		SourceSystem: {segs: []Segment{{Source: SourceSystem, Start: time.Second, End: 4 * time.Second, Text: said}}, done: rateSamples(10 * time.Second)},
		SourceMic: {segs: []Segment{
			{Source: SourceMic, Start: time.Second, End: 4 * time.Second, Text: said},
			{Source: SourceMic, Start: 5 * time.Second, End: 6 * time.Second, Text: "my own words here"},
		}, done: rateSamples(10 * time.Second)},
	}}
	got := l.settled(o)
	if len(got) != 2 || got[0].Source != SourceSystem || got[1].Text != "my own words here" {
		t.Errorf("settled %+v, want the system line and the mic's own words", got)
	}
}

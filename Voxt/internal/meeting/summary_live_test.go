package meeting

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// liveSumChat corrects as fixingChat does and answers the nth summary
// request with "part n".
type liveSumChat struct {
	fixingChat
	smu  sync.Mutex
	sums []llm.Request
}

func (c *liveSumChat) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	if req.Messages[0].Role == llm.System {
		return c.fixingChat.Chat(ctx, req)
	}
	c.smu.Lock()
	c.sums = append(c.sums, req)
	n := len(c.sums)
	c.smu.Unlock()
	return llm.Response{Text: fmt.Sprintf(`{"transcript_summary":{"title":"T %d","content":"part %d"},"todo_list":["todo","todo %d"]}`, n, n, n)}, nil
}

// liveSummaryRun is a meeting whose lines at 0, 6 and 11 minutes are
// recognised and corrected while it records, then corrected and
// summarised after it ends.
func liveSummaryRun(t *testing.T, tuning settings.MeetingTuning, finalOnly ...store.MeetingSegment) (*liveSumChat, Summary) {
	t.Helper()
	rows := []store.MeetingSegment{
		{Idx: -1, Source: store.SegmentMic, Speaker: "me", StartMS: 0, EndMS: 1000, Text: "Box one"},
		{Idx: -1, Source: store.SegmentMic, Speaker: "me", StartMS: 6 * 60000, EndMS: 6*60000 + 1000, Text: "Box two"},
		{Idx: -1, Source: store.SegmentMic, Speaker: "me", StartMS: 11 * 60000, EndMS: 11*60000 + 1000, Text: "Box three"},
	}
	m, repo, _ := correctFixture(t, append(slices.Clone(rows), finalOnly...)...)
	chat := &liveSumChat{}
	m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return chat, nil }
	m.cfg.Tuning = func() settings.MeetingTuning { return tuning }
	m.cfg.correctOverlap = m.startCorrectOverlap("m")
	seg := func(r store.MeetingSegment) Segment {
		return Segment{Source: SourceMic, Speaker: r.Speaker, Start: time.Duration(r.StartMS) * time.Millisecond, Text: r.Text}
	}
	m.feedCorrection("m", []Segment{seg(rows[0]), seg(rows[1])})
	m.feedCorrection("m", []Segment{seg(rows[2])})
	m.correctAndSummarize(context.Background(), "m")
	mt, _, err := repo.Meeting(context.Background(), "m")
	if err != nil {
		t.Fatal(err)
	}
	sum, ok := ParseStoredSummary(mt.Summary)
	if !ok {
		t.Fatalf("no summary: %q", mt.Summary)
	}
	return chat, sum
}

func lastMessage(r llm.Request) string { return r.Messages[len(r.Messages)-1].Content }

// TestSummaryWhileRecording: with SummaryLive set, each 5 minutes of the
// meeting go to the language model once a corrected line is past them,
// as a warm-up or as turns of one conversation; after the end, notes
// write the whole summary in one more turn, append only the last part,
// and its summary is the parts joined. Off, the summary waits for the end.
func TestSummaryWhileRecording(t *testing.T) {
	for _, c := range []struct {
		mode, body string
		requests   int
	}{
		{"", "part 1", 1},
		{"warm", "part 3", 3},
		{"notes", "part 3", 3},
		{"append", "part 1\n\npart 2\n\npart 3", 3},
	} {
		chat, sum := liveSummaryRun(t, settings.MeetingTuning{SummaryLive: c.mode, SummaryLiveMinutes: 5})
		if len(chat.sums) != c.requests || sum.Body != c.body {
			t.Fatalf("%q: %d summary requests, summary %q; want %d, %q", c.mode, len(chat.sums), sum.Body, c.requests, c.body)
		}
		end := chat.sums[len(chat.sums)-1]
		if !strings.Contains(lastMessage(end), "Voxt three") {
			t.Errorf("%q: the summary after the end has no last part: %q", c.mode, lastMessage(end))
		}
		if c.mode == "" {
			continue
		}
		first, second := chat.sums[0], chat.sums[1]
		if !strings.Contains(lastMessage(first), "Voxt one") || strings.Contains(lastMessage(first), "Voxt two") || !strings.Contains(lastMessage(second), "Voxt two") {
			t.Errorf("%q: the parts asked while it recorded: %q, %q", c.mode, lastMessage(first), lastMessage(second))
		}
		if c.mode == "warm" {
			if first.MaxTokens != 1 || second.MaxTokens != 1 || len(end.Messages) != 1 || !strings.Contains(lastMessage(end), "Voxt one") {
				t.Errorf("warm: max tokens %d, %d; the end's request %d messages", first.MaxTokens, second.MaxTokens, len(end.Messages))
			}
			continue
		}
		if len(second.Messages) != 3 || len(end.Messages) != 5 || strings.Contains(lastMessage(end), "Voxt one") {
			t.Errorf("%q: %d and %d messages, want the turns before each; the end asks %q", c.mode, len(second.Messages), len(end.Messages), lastMessage(end))
		}
		if whole := strings.Contains(lastMessage(end), "Write the summary of the whole meeting"); whole != (c.mode == "notes") {
			t.Errorf("%q: the end's turn %q", c.mode, lastMessage(end))
		}
		if c.mode == "append" && (sum.Title != "T 3" || !slices.Equal(sum.Todos, []string{"todo", "todo 1", "todo 2", "todo 3"})) {
			t.Errorf("append: title %q, to-dos %q", sum.Title, sum.Todos)
		}
	}
}

// TestSummaryWhileRecordingMissesATrack: a line before the last part that
// only the final pass recognised (the system track with MTD) is in no
// part, so the summary reads the whole meeting in one request.
func TestSummaryWhileRecordingMissesATrack(t *testing.T) {
	them := store.MeetingSegment{Idx: -1, Source: store.SegmentSystem, StartMS: 3 * 60000, EndMS: 3*60000 + 1000, Text: "their line"}
	for _, mode := range []string{"notes", "append"} {
		chat, sum := liveSummaryRun(t, settings.MeetingTuning{SummaryLive: mode, SummaryLiveMinutes: 5}, them)
		end := chat.sums[len(chat.sums)-1]
		if len(end.Messages) != 1 || !strings.Contains(lastMessage(end), "their line") || !strings.Contains(lastMessage(end), "Voxt one") || sum.Body != "part 3" {
			t.Errorf("%s: the end asks %d messages, %q; summary %q", mode, len(end.Messages), lastMessage(end), sum.Body)
		}
	}
}

func TestLiveSummaryUsesFinalSpeakers(t *testing.T) {
	for _, tc := range []struct {
		name, mode, first, named, want string
		reuse                          bool
	}{
		{"renumbered", "append", "s2", "", "Speaker 2：I will call", false},
		{"lost label", "notes", "", "", "Them：I will call", false},
		{"renamed", "notes", "s1", "s1", "Pat：I will call", false},
		{"tail name", "append", "s1", "s2", "Pat：Thanks", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			m, repo, _ := correctFixture(t,
				store.MeetingSegment{Idx: -1, Source: store.SegmentSystem, Speaker: tc.first, EndMS: 1000, Text: "I will call"},
				store.MeetingSegment{Idx: -1, Source: store.SegmentSystem, Speaker: "s2", StartMS: 360000, EndMS: 361000, Text: "Thanks"},
			)
			chat := &liveSumChat{}
			m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return chat, nil }
			m.cfg.Tuning = func() settings.MeetingTuning {
				return settings.MeetingTuning{SummaryLive: tc.mode, SummaryLiveMinutes: 5}
			}
			m.cfg.correctOverlap = m.startCorrectOverlap("m")
			m.feedCorrection("m", []Segment{
				{Source: SourceSystem, Speaker: "s1", Text: "I will call"},
				{Source: SourceSystem, Speaker: "s2", Start: 6 * time.Minute, Text: "Thanks"},
			})
			if tc.named != "" {
				if err := m.RenameSpeakers(ctx, "m", map[string]string{tc.named: "Pat"}); err != nil {
					t.Fatal(err)
				}
			}
			m.correctAndSummarize(ctx, "m")
			if len(chat.sums) != 2 || !strings.Contains(lastMessage(chat.sums[0]), "Speaker 1：I will call") {
				t.Fatal("missing live summary of the first speaker")
			}
			last := chat.sums[1]
			if (len(last.Messages) > 1) != tc.reuse || !strings.Contains(lastMessage(last), tc.want) {
				t.Fatalf("final request has %d messages, want reuse=%v and %q", len(last.Messages), tc.reuse, tc.want)
			}
			mt, rows, err := repo.Meeting(ctx, "m")
			sum, ok := ParseStoredSummary(mt.Summary)
			if err != nil || !ok || !strings.Contains(sum.Body, "part 2") || strings.Contains(sum.Body, "part 1") != tc.reuse {
				t.Fatalf("unexpected saved summary: %q, %v", sum.Body, err)
			}
			if len(rows) != 2 || rows[0].Speaker != tc.first || (tc.named != "" && speakerNames(mt.Speakers)[tc.named] != "Pat") {
				t.Fatalf("unexpected saved summary or speakers: %q, %v, %v", sum.Body, rows, err)
			}
		})
	}
}

func TestLiveSummaryChecksOnlyLinesSent(t *testing.T) {
	first := Segment{Source: SourceSystem, Speaker: "s1", Text: "I will call"}
	late := Segment{Source: SourceSystem, Speaker: "s2", Text: "I will email"}
	last := Segment{Source: SourceMic, Speaker: "me", Start: 6 * time.Minute, Text: "Thanks"}
	for name, final := range map[string][]Segment{
		"late turn at same millisecond": {first, late, last},
		"removed turn":                  {last},
		"changed words":                 {{Source: SourceSystem, Speaker: "s1", Text: "I won't call"}, last},
	} {
		t.Run(name, func(t *testing.T) {
			m, _, _ := correctFixture(t)
			m.cfg.Tuning = func() settings.MeetingTuning {
				return settings.MeetingTuning{SummaryLive: "notes", SummaryLiveMinutes: 5}
			}
			o := m.startCorrectOverlap("m")
			defer o.cancel()
			chat := &liveSumChat{}
			o.sum.feed([]Segment{first, last})
			o.sum.advance(chat, nil)
			o.sum.feed([]Segment{late})
			if _, ok := o.sum.finish(t.Context(), chat, final, nil, 0, nil); ok || len(chat.sums) != 1 {
				t.Fatalf("reused a stale turn: %d requests", len(chat.sums))
			}
		})
	}
}

// TestSummaryLiveMinutesTuned: the parts asked while it records are
// SummaryLiveMinutes long, 10 minutes when unset.
func TestSummaryLiveMinutesTuned(t *testing.T) {
	for minutes, want := range map[int]int{0: 2, 5: 3} {
		chat, _ := liveSummaryRun(t, settings.MeetingTuning{SummaryLive: "append", SummaryLiveMinutes: minutes})
		if len(chat.sums) != want {
			t.Errorf("%d minutes: %d summary requests, want %d", minutes, len(chat.sums), want)
		}
	}
}

// TestSummaryCharsTuned: SummaryChars sets the summary's length limit in
// place of the one the meeting's length gives.
func TestSummaryCharsTuned(t *testing.T) {
	for chars, want := range map[int]string{0: "within 1200 characters", 2500: "within 2500 characters"} {
		m, _, chat := summaryFixture(t, 9)
		m.cfg.Tuning = func() settings.MeetingTuning {
			return settings.MeetingTuning{SummaryWindowWords: 15, SummaryChars: chars}
		}
		if err := m.GenerateMeetingSummary(context.Background(), "m"); err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(chat.prompts[0], want) {
			t.Errorf("%d characters: the prompt has no %q", chars, want)
		}
	}
}

// TestSummaryInWindowsTuned: SummaryInWindows summarises the meeting in
// windows even when the model takes it whole.
func TestSummaryInWindowsTuned(t *testing.T) {
	for _, on := range []bool{false, true} {
		m, _, chat := summaryFixture(t, 9)
		m.cfg.Tuning = func() settings.MeetingTuning {
			return settings.MeetingTuning{SummaryWindowWords: 15, SummaryInWindows: on}
		}
		if err := m.GenerateMeetingSummary(context.Background(), "m"); err != nil {
			t.Fatal(err)
		}
		if (len(chat.prompts) > 1) != on {
			t.Errorf("in windows %v: %d requests", on, len(chat.prompts))
		}
	}
}

// Keep the first language we can name, even if the opening was inconclusive.
func TestSummaryWhileRecordingNamesLanguage(t *testing.T) {
	const en = "We will lock the budget next week."
	const zh = "我们下周把预算定下来。好的，财务那边我来跟进。我们下周把预算定下来。"
	const intro = "okay hello testing"
	for _, tc := range []struct {
		name  string
		lines [3]string
		want  [3]string
	}{
		{"early", [3]string{en, en, zh}, [3]string{"English", "English", "English"}},
		{"late", [3]string{intro, en, zh}, [3]string{transcriptLanguage, "English", "English"}},
		{"last", [3]string{intro, intro, zh}, [3]string{transcriptLanguage, transcriptLanguage, "Chinese"}},
		{"portuguese", [3]string{"A ata do projeto.", "Vamos revisar.", "Até amanhã."}, [3]string{transcriptLanguage, transcriptLanguage, transcriptLanguage}},
		{"dutch", [3]string{"We beginnen in de zaal.", "Is dat goed?", "Tot morgen."}, [3]string{transcriptLanguage, transcriptLanguage, transcriptLanguage}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := &Manager{}
			s := newLiveSummary(settings.MeetingTuning{SummaryLive: summaryLiveNotes, SummaryLiveMinutes: 5}, "", m.mainLanguage)
			defer s.cancel()
			lines := []Segment{
				{Source: SourceMic, Text: tc.lines[0]},
				{Source: SourceMic, Start: 6 * time.Minute, Text: tc.lines[1]},
				{Source: SourceMic, Start: 11 * time.Minute, Text: tc.lines[2]},
			}
			s.feed(lines)
			chat := &liveSumChat{}
			s.advance(chat, nil)
			if _, ok := s.finish(t.Context(), chat, lines, nil, 0, nil); !ok || len(chat.sums) != len(tc.want) {
				t.Fatalf("finished=%v, got %d requests, want 3", ok, len(chat.sums))
			}
			for i, want := range tc.want {
				if !strings.Contains(lastMessage(chat.sums[i]), "User's main language:\n"+want) {
					t.Errorf("part %d: expected %q", i+1, want)
				}
			}
		})
	}
}

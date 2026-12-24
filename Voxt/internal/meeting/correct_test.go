package meeting

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

// fixingChat corrects "Box" to "Voxt" and drops the filler "嗯" in each
// line it is asked about, leaving out the line "skip me", and answers a summary request with a
// summary of what it was given.
type fixingChat struct {
	mu     sync.Mutex
	reqs   []llm.Request
	effort string // the reasoning_effort the service was sent
}

func (f *fixingChat) Chat(_ context.Context, req llm.Request) (llm.Response, error) {
	f.mu.Lock()
	f.reqs = append(f.reqs, req)
	f.mu.Unlock()
	last := req.Messages[len(req.Messages)-1].Content
	if req.Messages[0].Role != llm.System {
		b, _ := json.Marshal(map[string]any{"transcript_summary": map[string]string{"title": "T", "content": last}, "todo_list": []string{}})
		return llm.Response{Text: string(b)}, nil
	}
	var lines []correctLine
	_ = json.Unmarshal([]byte(last), &lines)
	var out []correctLine
	for _, l := range lines {
		if l.Text != "skip me" {
			out = append(out, correctLine{I: l.I, Text: strings.ReplaceAll(strings.ReplaceAll(l.Text, "Box", "Voxt"), "嗯", "")})
		}
	}
	b, _ := json.Marshal(out)
	return llm.Response{Text: "```json\n" + string(b) + "\n```", Effort: f.effort}, nil
}

func correctFixture(t *testing.T, segs ...store.MeetingSegment) (*Manager, store.Meetings, *fixingChat) {
	t.Helper()
	ctx := context.Background()
	s, err := sqlitestore.Open(ctx, filepath.Join(t.TempDir(), "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	created, err := s.Meetings().CreateMeeting(ctx, store.Meeting{ID: "m", CreatedAt: time.Now(), Status: store.MeetingDone, Mode: store.MeetingModeMeeting})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Meetings().AppendSegments(ctx, created.Seq, segs); err != nil {
		t.Fatal(err)
	}
	chat := &fixingChat{}
	m := NewManager(Config{
		Store:    s.Meetings(),
		Settings: func() settings.Meeting { return settings.Meeting{} },
		LLM:      func(context.Context, string) (SummaryChat, error) { return chat, nil },
		Context: func(context.Context) TranscriptContext {
			return TranscriptContext{Terms: []compose.Term{{Term: "Voxt", Aliases: []string{"Box"}}}, Notes: "We say Voxt.", Speech: "A Voxt product meeting"}
		},
	})
	return m, s.Meetings(), chat
}

// #4018: the lines are corrected in place with the dictionary and speech
// context; what the answer leaves out stays as recognised.
func TestCorrectTranscript(t *testing.T) {
	m, repo, chat := correctFixture(t,
		store.MeetingSegment{Idx: -1, Source: store.SegmentMic, Speaker: "me", StartMS: 0, EndMS: 900, Text: "Box is free"},
		store.MeetingSegment{Idx: -1, Source: store.SegmentSystem, StartMS: 1000, EndMS: 1900, Text: "skip me"},
		store.MeetingSegment{Idx: -1, Source: store.SegmentMic, Speaker: "me", StartMS: 2000, EndMS: 2900, Text: "try Box Up", Translation: "kept"},
	)
	ctx := context.Background()
	if err := m.CorrectTranscript(ctx, "m"); err != nil {
		t.Fatal(err)
	}
	_, segs, _ := repo.Meeting(ctx, "m")
	got := []string{}
	for _, s := range segs {
		got = append(got, s.Text)
	}
	if strings.Join(got, "|") != "Voxt is free|skip me|try Voxt Up" {
		t.Fatalf("texts %q", got)
	}
	if s := segs[2]; s.StartMS != 2000 || s.Speaker != "me" || s.Translation != "kept" || s.Source != store.SegmentMic {
		t.Fatalf("line changed beyond its text: %+v", s)
	}
	sys := chat.reqs[0].Messages[0].Content
	for _, want := range []string{"- Voxt (heard as: Box)", "We say Voxt.", "A Voxt product meeting"} {
		if !strings.Contains(sys, want) {
			t.Fatalf("system prompt lacks %q:\n%s", want, sys)
		}
	}
	// A meeting without a context of its own asks as before; one written
	// after the meeting follows the speech context in the next correction.
	if want, _ := correctSystem(m.cfg.Context(ctx), "", ""); sys != want {
		t.Fatalf("system prompt without a meeting context changed:\n%s\nwant:\n%s", sys, want)
	}
	if err := repo.SetMeetingContext(ctx, "m", "Roadmap review with Priya"); err != nil {
		t.Fatal(err)
	}
	if err := m.CorrectTranscript(ctx, "m"); err != nil {
		t.Fatal(err)
	}
	edited := chat.reqs[len(chat.reqs)-1].Messages[0].Content
	if want := strings.Replace(sys, "A Voxt product meeting", "A Voxt product meeting\n\nRoadmap review with Priya", 1); edited != want {
		t.Fatalf("system prompt after the meeting's context was written:\n%s\nwant:\n%s", edited, want)
	}
}

func TestCorrectSystemBlankStyleUsesDefault(t *testing.T) {
	for _, style := range []string{"", " \n\t"} {
		if got, _ := correctSystem(TranscriptContext{}, "Box", style); got != correctPrompt {
			t.Fatalf("blank style %q changed the prompt:\n%s", style, got)
		}
	}
}

// The default style keeps what a speaker said even where it looks
// redundant: in batches of a few lines a model without thinking deleted
// repeats, false starts and taken-back words, and turned numbers from
// words to digits or back (behavior.md 5.31c: WER 0.143 to 0.114 on a replay).
func TestCorrectionKeepsWhatWasSaid(t *testing.T) {
	sys, _ := correctSystem(TranscriptContext{}, "Box", "")
	for _, want := range []string{"repeated words and phrases", "false starts", `"ten, no, twenty" stays as it is`, "Leave numbers in the form recognition wrote them"} {
		if !strings.Contains(sys, want) {
			t.Errorf("the default correction prompt lacks %q:\n%s", want, sys)
		}
	}
}

// #4134: every correction batch uses the chosen style, while the summary
// keeps its own prompt and the JSON correction contract stays intact.
func TestCorrectTranscriptCustomStyle(t *testing.T) {
	var segs []store.MeetingSegment
	for i := range 260 {
		segs = append(segs, store.MeetingSegment{Idx: i, Source: store.SegmentMic, Text: "Box"})
	}
	m, _, chat := correctFixture(t, segs...)
	m.cfg.Clean = func() settings.CleanTuning { return settings.CleanTuning{PartWords: 130} } // two parts of 130 lines
	style := strings.TrimSpace(strings.Repeat("保持原语气，句子简洁。Keep English product names. ", 20))
	m.cfg.Settings = func() settings.Meeting {
		return settings.Meeting{CorrectionStyle: style, Feature: settings.Feature{Prompt: "SUMMARY STYLE ONLY"}}
	}
	m.correctAndSummarize(context.Background(), "m")
	if len(chat.reqs) != 3 {
		t.Fatalf("%d requests, want two correction batches and a summary", len(chat.reqs))
	}
	for i, req := range chat.reqs[:2] {
		sys := req.Messages[0].Content
		for _, want := range []string{style, "You proofread a meeting transcript", "Answer with only a JSON array", "We say Voxt."} {
			if !strings.Contains(sys, want) {
				t.Fatalf("batch %d system prompt lacks %q:\n%s", i, want, sys)
			}
		}
		for _, unwanted := range []string{"Drop only filler sounds", "SUMMARY STYLE ONLY"} {
			if strings.Contains(sys, unwanted) {
				t.Fatalf("batch %d system prompt contains %q:\n%s", i, unwanted, sys)
			}
		}
	}
	var summary string
	for _, msg := range chat.reqs[2].Messages {
		summary += msg.Content
	}
	if !strings.Contains(summary, "SUMMARY STYLE ONLY") || strings.Contains(summary, style) {
		t.Fatalf("summary mixed up the prompts:\n%s", summary)
	}
}

// After a meeting the summary reads the corrected transcript.
func TestSummaryReadsCorrectedTranscript(t *testing.T) {
	m, repo, chat := correctFixture(t, store.MeetingSegment{Idx: -1, Source: store.SegmentMic, Speaker: "me", Text: "Box ships today"})
	ctx := context.Background()
	updated := ""
	m.cfg.Updated = func(id string) { updated = id } // the app shows the result (11-15)
	m.correctAndSummarize(ctx, "m")
	if updated != "m" {
		t.Fatalf("Updated(%q), want the meeting's id", updated)
	}
	mt, _, _ := repo.Meeting(ctx, "m")
	sum, _ := ParseStoredSummary(mt.Summary)
	if len(chat.reqs) != 2 || !strings.Contains(sum.Body, "Voxt ships today") {
		t.Fatalf("%d requests, summary %q", len(chat.reqs), sum.Body)
	}
}

// TestCorrectionPartsLikeDictation: the correction groups a meeting's
// lines into requests as a dictation's clean-up groups a long text's
// sentences into parts: the same word count, the same part size
// (settings.CleanTuning.PartWords) and the same balanced cut.
func TestCorrectionPartsLikeDictation(t *testing.T) {
	var segs []store.MeetingSegment
	var text []string
	for i := range 60 {
		line := fmt.Sprintf("Line %d goes over the plan for the %sweek.", i, strings.Repeat("next ", i%9))
		segs = append(segs, store.MeetingSegment{Idx: i, Text: line})
		text = append(text, line)
	}
	segs = append(segs, store.MeetingSegment{Idx: 60, Text: "  "})
	for _, words := range []int{0, 50} {
		var got, want []int
		for _, b := range (&corrector{clean: settings.CleanTuning{PartWords: words}}).batches(segs) {
			got = append(got, len(b))
		}
		for _, p := range compose.PiecesOf(strings.Join(text, "\n"), settings.Or(words, compose.PieceWords)) {
			want = append(want, strings.Count(p.Text, "\n")+1)
		}
		if len(got) < 2 || !slices.Equal(got, want) {
			t.Errorf("part words %d: requests of %v lines, a dictation's parts of %v sentences", words, got, want)
		}
	}
}

func TestParseCorrectionIgnoresOtherLines(t *testing.T) {
	batch := []store.MeetingSegment{{Idx: 4, Text: "a"}}
	if got := parseCorrection(`[{"i":4,"text":" b "},{"i":9,"text":"x"}]`, batch); len(got) != 1 || got[4] != "b" {
		t.Fatalf("%v", got)
	}
	if got := parseCorrection("sorry, I cannot", batch); len(got) != 0 {
		t.Fatalf("%v", got)
	}
}

// A line the correction leaves without a word ("嗯" → "。") goes from the
// transcript, as a recognised line of only punctuation never comes in.
func TestCorrectionDropsALineLeftWithoutWords(t *testing.T) {
	m, repo, _ := correctFixture(t,
		store.MeetingSegment{Idx: -1, Source: store.SegmentSystem, StartMS: 0, EndMS: 900, Text: "Box is free"},
		store.MeetingSegment{Idx: -1, Source: store.SegmentSystem, StartMS: 1000, EndMS: 1900, Text: "嗯。"},
	)
	ctx := context.Background()
	if err := m.CorrectTranscript(ctx, "m"); err != nil {
		t.Fatal(err)
	}
	_, segs, _ := repo.Meeting(ctx, "m")
	if len(segs) != 1 || segs[0].Text != "Voxt is free" {
		t.Fatalf("lines after the correction: %+v", segs)
	}
}

// failingChat fails every request.
type failingChat struct{}

func (failingChat) Chat(context.Context, llm.Request) (llm.Response, error) {
	return llm.Response{}, errors.New("rate limited")
}

// A correction or summary that fails after the meeting is in the log, not
// dropped (11-15).
func TestCorrectAndSummarizeWarns(t *testing.T) {
	m, _, _ := correctFixture(t, store.MeetingSegment{Idx: -1, Source: store.SegmentMic, Speaker: "me", Text: "Box ships today"})
	var got []string
	m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return failingChat{}, nil }
	m.cfg.Warn = func(msg string) { got = append(got, msg) }
	m.correctAndSummarize(context.Background(), "m")
	if len(got) != 2 || !strings.HasPrefix(got[0], "correct: ") || !strings.Contains(got[0], "rate limited") || !strings.HasPrefix(got[1], "summary: ") {
		t.Fatalf("warnings %q", got)
	}
}

// A line's live translation goes under that line (11-15: the snapshot's
// lines all had store index 0, so the first line's translation went under
// every line and the others' under none).
func TestLiveTranslationFindsItsLine(t *testing.T) {
	m, _, _ := correctFixture(t)
	m.commitSegment(Segment{Source: SourceSystem, Text: "one"}, nil)
	m.commitSegment(Segment{Source: SourceSystem, Start: time.Second, Text: "two"}, nil)
	m.segWrites.Wait()
	m.mu.Lock()
	m.initTranslator()
	tr := m.translator
	m.mu.Unlock()
	m.applyTranslation(tr, tr.Gen(), 1, "二")
	segs := m.Current().Segments
	if len(segs) != 2 || segs[0].Translation != "" || segs[1].Translation != "二" {
		t.Fatalf("%+v", segs)
	}
}

// failTextChat fails the requests that carry the text fail: batches are
// asked together, so which one arrives second is up to the scheduler.
type failTextChat struct {
	inner *fixingChat
	fail  string
	err   error
}

func (f *failTextChat) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	if strings.Contains(req.Messages[len(req.Messages)-1].Content, f.fail) {
		return llm.Response{}, f.err
	}
	return f.inner.Chat(ctx, req)
}

// failWrites fails the correction's save.
type failWrites struct{ store.Meetings }

func (failWrites) UpdateSegmentTexts(context.Context, int64, map[int]string) error {
	return errors.New("disk full")
}

// A correction whose save fails surfaces and leaves every line as
// recognised: no half-corrected transcript reaches the summary.
func TestCorrectTranscriptWriteFailureIsWhole(t *testing.T) {
	m, repo, _ := correctFixture(t,
		store.MeetingSegment{Idx: -1, Source: store.SegmentMic, Speaker: "me", Text: "Box one"},
		store.MeetingSegment{Idx: -1, Source: store.SegmentMic, Speaker: "me", Text: "Box two"},
	)
	m.cfg.Store = failWrites{repo}
	ctx := context.Background()
	if err := m.CorrectTranscript(ctx, "m"); err == nil || !strings.Contains(err.Error(), "disk full") {
		t.Fatalf("the failed save surfaced as %v", err)
	}
	_, segs, _ := repo.Meeting(ctx, "m")
	for _, s := range segs {
		if !strings.HasPrefix(s.Text, "Box ") {
			t.Fatalf("line %d was corrected by halves: %q", s.Idx, s.Text)
		}
	}
}

// A batch whose request fails keeps the recognised text, and the other
// batches still land (the per-part fallback of dictation, 5.31a): a
// flaky request no longer undoes the whole correction. The failure still
// surfaces, so it is logged.
func TestCorrectTranscriptBatchFailureKeepsOtherBatches(t *testing.T) {
	var segs []store.MeetingSegment
	for i := 0; i <= 1; i++ {
		segs = append(segs, store.MeetingSegment{Idx: i, Source: store.SegmentMic, StartMS: int64(i * 1000), EndMS: int64(i*1000 + 900), Text: "Box line"})
	}
	segs[1].Text = "Box last"
	m, repo, chat := correctFixture(t, segs...)
	m.cfg.Clean = func() settings.CleanTuning { return settings.CleanTuning{PartWords: 2} } // a part per line
	m.cfg.LLM = func(context.Context, string) (SummaryChat, error) {
		return &failTextChat{inner: chat, fail: "Box last", err: errors.New("the model stopped")}, nil
	}
	ctx := context.Background()
	if err := m.CorrectTranscript(ctx, "m"); err == nil {
		t.Fatal("the second batch's failure did not surface")
	}
	_, got, err := repo.Meeting(ctx, "m")
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range got {
		want := "Voxt line"
		if s.Idx == 1 {
			want = "Box last" // the failed batch's line stays as recognised
		}
		if s.Text != want {
			t.Fatalf("line %d: %q, want %q", s.Idx, s.Text, want)
		}
	}
}

// TestCorrectTranscriptBoundsReasoning: the proofreading request carries
// the low-effort thinking bound (revert: it goes out with no Thinking).
func TestCorrectTranscriptBoundsReasoning(t *testing.T) {
	m, _, chat := correctFixture(t,
		store.MeetingSegment{Idx: 0, Source: store.SegmentMic, Text: "Box one"},
		store.MeetingSegment{Idx: 1, Source: store.SegmentMic, Text: "Box two"},
	)
	if err := m.CorrectTranscript(context.Background(), "m"); err != nil {
		t.Fatal(err)
	}
	if len(chat.reqs) != 1 {
		t.Fatalf("requests %d", len(chat.reqs))
	}
	th := chat.reqs[0].Thinking
	if th == nil || th.Mode != llm.ThinkEffort || th.Effort != "low" {
		t.Fatalf("correction request thinking %+v", th)
	}
}

func TestTranslationCacheAcrossTargets(t *testing.T) {
	m, repo, _ := correctFixture(t, store.MeetingSegment{Idx: 0, Source: store.SegmentMic, Text: "hello"}, store.MeetingSegment{Idx: 1, Source: store.SegmentMic, Text: "bye"})
	ctx := t.Context()
	mt, _, err := repo.Meeting(ctx, "m")
	if err != nil {
		t.Fatal(err)
	}
	m.id, m.seq = "m", mt.Seq
	m.snap.Segments = []Segment{{StoreIdx: 1, Text: "bye"}}
	set := func(target, main string) {
		t.Helper()
		if err := m.SetTranslate("m", target, main); err != nil {
			t.Fatal(err)
		}
	}
	set("ja", "")
	for i := range 2 {
		if err := repo.UpdateSegmentTranslation(ctx, mt.Seq, i, "old"); err != nil {
			t.Fatal(err)
		}
	}
	m.snap.Segments[0].Translation = "old"
	previous := m.Current()
	for _, target := range []string{"", "ja", ""} {
		set(target, "")
		if m.Current().Segments[0].Translation != "old" {
			t.Fatal("lost translation on toggle")
		}
	}
	set("ja", "en")
	if m.Current().Segments[0].Translation != "" || previous.Segments[0].Translation != "old" {
		t.Fatal("wrong cached translation after switching to automatic")
	}
	_, rows, err := repo.Meeting(ctx, "m")
	if err != nil || len(rows) != 2 || rows[0].Translation != "" || rows[1].Translation != "" {
		t.Fatalf("old translations persisted: %+v %v", rows, err)
	}
}

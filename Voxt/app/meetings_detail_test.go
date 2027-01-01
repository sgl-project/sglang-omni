package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestMeetingDetailExportsFiles(t *testing.T) {
	a, _, tt := newTestApp(t)
	repo := a.lib.store.Meetings()
	ctx := context.Background()
	rec, err := repo.CreateMeeting(ctx, store.Meeting{
		ID: "m-exp", CreatedAt: time.Date(2026, 11, 8, 10, 0, 0, 0, time.UTC),
		Status: store.MeetingDone, Mode: store.MeetingModeMeeting, Title: "Budget/Q3",
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := repo.AppendSegments(ctx, rec.Seq, []store.MeetingSegment{
		{Source: store.SegmentMic, Text: "budget review", StartMS: 0, EndMS: 1000},
		{Idx: 1, Source: store.SegmentSystem, Text: "closing", StartMS: 4000, EndMS: 5000},
		{Idx: 2, Source: store.SegmentSystem, Text: "recovered turn", StartMS: 2000, EndMS: 3000},
	}); err != nil {
		t.Fatal(err)
	}
	saved := chooseExportFile
	t.Cleanup(func() { chooseExportFile = saved })
	dir := t.TempDir()
	var names []string
	chooseExportFile = func(a *app, _, name string, then func(string)) {
		names = append(names, name)
		then(filepath.Join(dir, name))
	}
	tt.SetSize(windowWidth, 1400)
	a.navigate("/meetings")
	a.openMeetingDetail("m-exp")
	frames(tt)
	if rows := a.mv.detailView.Segments; len(rows) != 3 || rows[1].Index != 2 || rows[1].Text != "recovered turn" {
		t.Fatalf("recovered turn out of order: %+v", rows)
	}
	for _, label := range []string{"Export .txt…", "Export Markdown…"} {
		clickControl(t, tt, "More")
		if err := tt.ChooseMenuItem("Export…", label); err != nil {
			t.Fatal(err)
		}
		frames(tt)
	}
	if strings.Join(names, ",") != "Budget-Q3.txt,Budget-Q3.md" {
		t.Fatalf("default names %q", names)
	}
	for _, name := range names {
		data, err := os.ReadFile(filepath.Join(dir, name))
		text := string(data)
		if err != nil || !strings.Contains(text, "budget review") || strings.Index(text, "recovered turn") < 0 ||
			strings.Index(text, "recovered turn") >= strings.Index(text, "closing") {
			t.Errorf("%s: %q %v", name, data, err)
		}
	}
	if md, _ := os.ReadFile(filepath.Join(dir, "Budget-Q3.md")); !strings.Contains(string(md), "Budget/Q3") {
		t.Errorf("markdown lacks the title: %q", md)
	}
}

// TestMeetingDetailCopiesAndExportsTheSummary: the summary shows with its
// takeaways and to-dos, and its buttons copy it and save it as Markdown; a
// meeting without a summary has neither button.
func TestMeetingDetailCopiesAndExportsTheSummary(t *testing.T) {
	a, _, tt := newTestApp(t)
	repo := a.lib.store.Meetings()
	ctx := context.Background()
	blob, err := meeting.Summary{
		Title: "Release plan", Body: "We talked about the release.",
		Takeaways: []string{"We ship on Friday", "The login page may slip"}, Todos: []string{"Send the notes", "Book the room"},
	}.EncodeJSON()
	if err != nil {
		t.Fatal(err)
	}
	for _, m := range []store.Meeting{
		{ID: "m-sum", Title: "Weekly sync", Summary: blob},
		{ID: "m-none", Title: "No summary"},
	} {
		m.CreatedAt, m.Status, m.Mode = time.Date(2026, 11, 8, 10, 0, 0, 0, time.UTC), store.MeetingDone, store.MeetingModeMeeting
		rec, err := repo.CreateMeeting(ctx, m)
		if err != nil {
			t.Fatal(err)
		}
		if err := repo.AppendSegments(ctx, rec.Seq, []store.MeetingSegment{{Source: store.SegmentMic, Text: "budget review", StartMS: 0, EndMS: 1000}}); err != nil {
			t.Fatal(err)
		}
	}
	saved := chooseExportFile
	t.Cleanup(func() { chooseExportFile = saved })
	dir := t.TempDir()
	var name string
	chooseExportFile = func(a *app, _, n string, then func(string)) {
		name = n
		then(filepath.Join(dir, n))
	}
	var copied string
	a.copyText = func(s string) error { copied = s; return nil }
	tt.SetSize(windowWidth, 1400)
	a.navigate("/meetings")
	a.openMeetingDetail("m-sum")
	frames(tt)
	want := "# Release plan\n\nWe talked about the release.\n\n## Key takeaways\n\n- We ship on Friday\n- The login page may slip\n\n## To-dos\n\n- [ ] Send the notes\n- [ ] Book the room"
	if err := tt.ClickControl("Copy summary"); err != nil {
		t.Fatalf("%v (%q)", err, firstTexts(tt))
	}
	frames(tt)
	if copied != want {
		t.Errorf("copied %q", copied)
	}
	for _, text := range []string{"Key takeaways", "We ship on Friday", "The login page may slip", "To-dos", "Book the room"} {
		if !has(tt, text) {
			t.Errorf("%q does not show: %q", text, tt.Texts())
		}
	}
	clickControl(t, tt, "More")
	if err := tt.ChooseMenuItem("Export…", "Export summary"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if data, err := os.ReadFile(filepath.Join(dir, "Weekly sync.md")); name != "Weekly sync.md" || err != nil || string(data) != want {
		t.Errorf("exported %q: %q %v", name, data, err)
	}
	// The transcript's Markdown starts with the summary.
	clickControl(t, tt, "More")
	if err := tt.ChooseMenuItem("Export…", "Export Markdown…"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if data, _ := os.ReadFile(filepath.Join(dir, name)); !strings.HasPrefix(string(data), want+"\n\n## Transcript\n\n") || !strings.Contains(string(data), "budget review") {
		t.Errorf("the transcript's Markdown: %q", data)
	}

	a.openMeetingDetail("m-none")
	frames(tt)
	if err := tt.ClickControl("Copy summary"); err == nil {
		t.Error("a meeting without a summary offers to copy it")
	}
}

func TestMeetingRowOpensDetailAndDeleteConfirms(t *testing.T) {
	a, _, tt := newTestApp(t)
	repo := a.lib.store.Meetings()
	ctx := context.Background()
	if _, err := repo.CreateMeeting(ctx, store.Meeting{
		ID: "m-del", CreatedAt: time.Date(2026, 11, 8, 10, 0, 0, 0, time.UTC),
		Status: store.MeetingDone, Mode: store.MeetingModeMeeting, Title: "Weekly sync",
	}); err != nil {
		t.Fatal(err)
	}
	tt.SetSize(windowWidth, 900)
	a.navigate("/meetings")
	frames(tt)
	if err := tt.Click("Weekly sync"); err != nil {
		t.Fatalf("%v (%q)", err, firstTexts(tt))
	}
	frames(tt)
	if a.mv.detail == nil || a.mv.detail.id != "m-del" {
		t.Fatal("clicking the row did not open its detail")
	}
	clickControl(t, tt, "More")
	choose(t, tt, "Delete meeting…")
	clickControl(t, tt, "Cancel")
	if _, _, err := repo.Meeting(ctx, "m-del"); err != nil || a.mv.detail == nil {
		t.Fatalf("cancel deleted the meeting or closed its detail: %v", err)
	}
	clickControl(t, tt, "More")
	choose(t, tt, "Delete meeting…")
	if _, ok := tt.Find("Delete this meeting?"); !ok {
		t.Fatal("Delete did not ask first")
	}
	if err := tt.ClickControl("Delete meeting"); err != nil {
		t.Fatalf("%v (%q)", err, firstTexts(tt))
	}
	frames(tt)
	if _, _, err := repo.Meeting(ctx, "m-del"); err == nil {
		t.Fatal("confirming did not delete the meeting")
	}
}

// A long transcript builds only the rows in view, not every segment.
func TestMeetingLongTranscriptBuildsRowsInView(t *testing.T) {
	a, _, tt := newTestApp(t)
	repo := a.lib.store.Meetings()
	ctx := context.Background()
	rec, err := repo.CreateMeeting(ctx, store.Meeting{
		ID: "m-long", CreatedAt: time.Date(2026, 11, 8, 10, 0, 0, 0, time.UTC),
		Status: store.MeetingDone, Mode: store.MeetingModeMeeting, Title: "Long",
	})
	if err != nil {
		t.Fatal(err)
	}
	var segs []store.MeetingSegment
	for i := range 300 {
		segs = append(segs, store.MeetingSegment{Idx: i, Source: store.SegmentSystem, Text: fmt.Sprintf("line %d", i), StartMS: int64(i) * 3000, EndMS: int64(i)*3000 + 2500})
	}
	if err := repo.AppendSegments(ctx, rec.Seq, segs); err != nil {
		t.Fatal(err)
	}
	tt.SetSize(windowWidth, 900)
	a.navigate("/meetings")
	a.openMeetingDetail("m-long")
	frames(tt)
	if _, ok := tt.Find("line 0"); !ok {
		t.Fatalf("the first line is not shown (%q)", firstTexts(tt))
	}
	if _, ok := tt.Find("line 299"); ok {
		t.Fatal("the last of 300 lines was built with the first in view")
	}
}

func TestMeetingGroupAndDuration(t *testing.T) {
	now := time.Date(2026, 11, 8, 23, 0, 0, 0, time.Local)
	translator := i18n.NewTranslator("en")
	for at, want := range map[time.Time]string{
		time.Date(2026, 11, 8, 0, 0, 0, 0, time.Local):   "Today",
		time.Date(2026, 11, 7, 23, 59, 0, 0, time.Local): "Yesterday",
		time.Date(2026, 11, 1, 0, 0, 0, 0, time.Local):   "Previous 7 days",
		time.Date(2026, 10, 31, 23, 0, 0, 0, time.Local): "2026-10",
	} {
		if got := meetingGroup(translator, at, now); got != want {
			t.Errorf("meetingGroup(%v) = %q, want %q", at, got, want)
		}
	}
	for ms, want := range map[int64]string{20_000: "Under a minute", 31 * 60_000: "31 min", 95 * 60_000: "1 h 35 min"} {
		if got := meetingDuration(translator, ms); got != want {
			t.Errorf("meetingDuration(%d) = %q, want %q", ms, got, want)
		}
	}
	if got, want := meetingMeta(translator, store.Meeting{CreatedAt: now, DurationMS: 6 * 60_000}, now), "Today 23:00, 6 min"; got != want {
		t.Errorf("meetingMeta = %q, want %q", got, want)
	}
}

// Without a language model the summary says so once and links its page.
func TestMeetingDetailOpensLanguageModels(t *testing.T) {
	a, _, tt := newTestApp(t)
	if _, err := a.lib.store.Meetings().CreateMeeting(context.Background(), store.Meeting{
		ID: "m-llm", CreatedAt: time.Date(2026, 11, 8, 10, 0, 0, 0, time.UTC),
		Status: store.MeetingDone, Mode: store.MeetingModeMeeting,
	}); err != nil {
		t.Fatal(err)
	}
	tt.SetSize(windowWidth, 900)
	a.navigate("/meetings")
	a.openMeetingDetail("m-llm")
	frames(tt)
	if _, ok := tt.Find("Meeting at " + time.Date(2026, 11, 8, 10, 0, 0, 0, time.UTC).Local().Format("15:04")); !ok {
		t.Fatalf("no title (%q)", firstTexts(tt))
	}
	if _, ok := tt.Find("Ask about this meeting"); ok {
		t.Fatal("Ask shows without a language model")
	}
	if err := tt.ClickControl("Set up…"); err != nil {
		t.Fatalf("%v (%q)", err, firstTexts(tt))
	}
	frames(tt)
	if a.shownPath() != remotePath {
		t.Fatalf("went to %s", a.shownPath())
	}
}

func TestMeetingDetailOnlyOffersConfirmedVoices(t *testing.T) {
	tr := i18n.NewTranslator("en")
	input := meetingDetailStateInput{
		Meeting: store.Meeting{Status: store.MeetingDone, Mode: store.MeetingModeMeeting, Speakers: `{"s11":"Pat"}`},
	}
	for _, id := range []string{"", "me", "~5", "s0", "s01", "s+5", "s-5", "s5x", "s99999999999999999999"} {
		input.Segments = append(input.Segments, store.MeetingSegment{Speaker: id, Text: "said"})
	}
	state := buildMeetingDetailViewState(tr, input)
	if !state.SpeakerHelp || len(state.Voices) != 0 {
		t.Fatalf("unconfirmed IDs counted as speakers: %+v", state.Voices)
	}
	for _, id := range []string{"s11", "s5", "s11"} {
		input.Segments = append(input.Segments, store.MeetingSegment{Speaker: id, Text: "said"})
	}
	state = buildMeetingDetailViewState(tr, input)
	if state.SpeakerHelp || len(state.Voices) != 2 || state.Voices[0].ID != "s5" ||
		state.Voices[1].ID != "s11" || state.Voices[1].Name != "Pat" {
		t.Fatalf("expected only speakers 5 and 11 in order: %+v", state.Voices)
	}
}

func TestMeetingDetailExplainsSpeakerLabelsWithoutMTD(t *testing.T) {
	const guidance = "Download MOSS-Transcribe-Diarize to tell the other speakers apart after a meeting"
	for _, tc := range []struct {
		name      string
		installed bool
		speaker   string
		want      bool
	}{
		{name: "without MTD", want: true},
		{name: "with MTD", installed: true},
		{name: "preview never confirmed", speaker: "~5", want: true},
		{name: "speaker 5 in the transcript", speaker: "s5"},
		{name: "speaker 11 in the transcript", speaker: "s11"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a, _, tt := newTestApp(t)
			a.local = &fakeLocal{ASRP: &fakeTranscriptions{}}
			if tc.installed {
				a.local = &meetingMTDLocal{provider: &meetingDiarizerFake{}}
			}
			ctx := context.Background()
			repo := a.lib.store.Meetings()
			stored, err := repo.CreateMeeting(ctx, store.Meeting{
				ID: "m-speaker-help", CreatedAt: time.Date(2026, 11, 8, 10, 0, 0, 0, time.UTC),
				Status: store.MeetingDone, Mode: store.MeetingModeMeeting,
			})
			if err != nil {
				t.Fatal(err)
			}
			if tc.speaker != "" {
				line := meeting.Segment{Source: meeting.SourceSystem, Speaker: tc.speaker, Text: "Hello", End: time.Second, Final: true}
				if err := repo.AppendSegments(ctx, stored.Seq, []store.MeetingSegment{line.Row()}); err != nil {
					t.Fatal(err)
				}
			}
			tt.SetSize(windowWidth, 900)
			a.navigate("/meetings")
			a.openMeetingDetail("m-speaker-help")
			frames(tt)
			click(t, tt, "Transcript")
			if _, ok := tt.Find(guidance); ok != tc.want {
				t.Fatalf("guidance visible %v, want %v (%q)", ok, tc.want, firstTexts(tt))
			}
			if tc.speaker != "" {
				if _, ok := tt.Find("Speaker " + tc.speaker[1:]); ok != strings.HasPrefix(tc.speaker, "s") {
					t.Fatalf("unexpected speaker label for %q: %q", tc.speaker, firstTexts(tt))
				}
			}
			if tc.want {
				if err := tt.ClickControl("Open Models"); err != nil {
					t.Fatal(err)
				}
				frames(tt)
				if a.shownPath() != modelsPath {
					t.Fatalf("went to %s", a.shownPath())
				}
			}
		})
	}
}

// Installing MTD while a finished meeting is open hides the hint at once.
func TestMeetingDetailHidesSpeakerHintOnceMTDInstalled(t *testing.T) {
	const guidance = "Download MOSS-Transcribe-Diarize to tell the other speakers apart after a meeting"
	a, _, tt := newTestApp(t)
	a.local = &fakeLocal{ASRP: &fakeTranscriptions{}}
	if _, err := a.lib.store.Meetings().CreateMeeting(context.Background(), store.Meeting{
		ID: "m-speaker-install", CreatedAt: time.Date(2026, 11, 8, 10, 0, 0, 0, time.UTC),
		Status: store.MeetingDone, Mode: store.MeetingModeMeeting,
	}); err != nil {
		t.Fatal(err)
	}
	tt.SetSize(windowWidth, 900)
	a.navigate("/meetings")
	a.openMeetingDetail("m-speaker-install")
	click(t, tt, "Transcript")
	if _, ok := tt.Find(guidance); !ok {
		t.Fatalf("no guidance before MTD (%q)", firstTexts(tt))
	}
	a.local = &meetingMTDLocal{provider: &meetingDiarizerFake{}}
	frames(tt)
	if _, ok := tt.Find(guidance); ok {
		t.Fatalf("guidance still shows with MTD installed (%q)", firstTexts(tt))
	}
}

// #4019: an open meeting gets the room beside a narrow list, or the page
// alone in a narrow window, and its details scroll as one: the transcript
// is not a scroll box of its own under the summary.
func TestMeetingDetailIsWideAndScrollsOnce(t *testing.T) {
	a, _, tt := newTestApp(t)
	repo := a.lib.store.Meetings()
	ctx := context.Background()
	rec, err := repo.CreateMeeting(ctx, store.Meeting{
		ID: "m-wide", CreatedAt: time.Date(2026, 11, 8, 10, 0, 0, 0, time.UTC),
		Status: store.MeetingDone, Mode: store.MeetingModeMeeting, Title: "Wide",
	})
	if err != nil {
		t.Fatal(err)
	}
	long := strings.Repeat("a long transcript line ", 30)
	var segs []store.MeetingSegment
	for i := range 300 {
		segs = append(segs, store.MeetingSegment{Idx: i, Source: store.SegmentSystem, Text: fmt.Sprintf("line %d %s", i, long), StartMS: int64(i) * 3000, EndMS: int64(i)*3000 + 2500})
	}
	if err := repo.AppendSegments(ctx, rec.Seq, segs); err != nil {
		t.Fatal(err)
	}
	tt.SetSize(1280, 900)
	a.navigate("/meetings")
	a.loadMeetings()
	frames(tt)
	a.openMeetingDetail("m-wide")
	frames(tt)
	first, ok := tt.Find("line 0 " + long)
	if !ok {
		t.Fatalf("the first line is not shown (%q)", firstTexts(tt))
	}
	if first.W < 560 {
		t.Fatalf("the first line is %v wide: want over 560", first.W)
	}
	for range 40 {
		tt.Scroll(first.X+first.W/2, 600, 0, 2000)
		frames(tt)
	}
	if _, ok := tt.Find("line 299 " + long); !ok {
		t.Fatal("scrolling the details did not reach the last line")
	}
	tt.SetSize(800, 900)
	for range 40 { // the lines are taller now
		tt.Scroll(500, 600, 0, 2000)
		frames(tt)
	}
	if r, ok := tt.Find("line 299 " + long); !ok || r.X+r.W > 800 {
		t.Fatalf("in a narrow window the transcript is cut: %v %v", r, ok)
	}
}

// waitLoadingLine lets a "Loading…" line (want) show: it waits for the
// read to last (loadingShows).
func waitLoadingLine(tester *ui.Tester, want string) {
	if want == i18n.T("Loading…") {
		tester.Advance(loadingDelay)
		frames(tester)
	}
}

// Transcribe again shows only for a finished meeting that still has its
// recording (by default it is deleted once transcribed: the item then
// had nothing to work on); the menu always shows, for Dictionary….
func TestMeetingDetailReprocessNeedsRecording(t *testing.T) {
	translator := i18n.NewTranslator("en")
	for _, tc := range []struct {
		name               string
		status             store.MeetingStatus
		audio              string
		llm                bool
		reprocess, more    bool
		continueProcessing bool
	}{
		{"finished, recording deleted", store.MeetingDone, "", true, false, true, false},
		{"finished, recording deleted, no language model", store.MeetingDone, "", false, false, true, false}, // Dictionary… alone
		{"finished, recording kept", store.MeetingDone, "m1", false, true, true, false},
		{"interrupted, recording kept", store.MeetingInterrupted, "m1", false, false, true, true},
	} {
		state := buildMeetingDetailViewState(translator, meetingDetailStateInput{
			Meeting: store.Meeting{ID: "m1", Status: tc.status, Mode: store.MeetingModeMeeting, Audio: tc.audio}, CanUseLLM: tc.llm,
		})
		if state.CanReprocess != tc.reprocess || state.ShowMore != tc.more || state.CanContinue != tc.continueProcessing {
			t.Errorf("%s: reprocess %v, menu %v, continue %v; want %v, %v, %v", tc.name,
				state.CanReprocess, state.ShowMore, state.CanContinue, tc.reprocess, tc.more, tc.continueProcessing)
		}
	}
	// While the pass runs again the page says so, with how far it is, and offers no second start.
	state := buildMeetingDetailViewState(translator, meetingDetailStateInput{
		Meeting:        store.Meeting{ID: "m1", Status: store.MeetingFinishing, Mode: store.MeetingModeMeeting, Audio: "m1"},
		FinishingSince: time.Date(2026, 12, 20, 11, 30, 0, 0, time.UTC), FinishingPercent: 37,
	})
	if state.CanContinue || state.Working == nil || state.Working.Doing != "finishing" || state.Working.Percent != 37 {
		t.Errorf("running pass: continue %v, working %+v", state.CanContinue, state.Working)
	}
}

// Close in the header of a meeting with Ask shown closes the detail
// without the rest of that frame reading the cleared state.
func TestMeetingDetailClosesWithAskShown(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.local = readyLocal()
	repo, ctx := a.lib.store.Meetings(), context.Background()
	rec, err := repo.CreateMeeting(ctx, store.Meeting{
		ID: "m-close", CreatedAt: time.Date(2026, 11, 8, 10, 0, 0, 0, time.UTC),
		Status: store.MeetingDone, Mode: store.MeetingModeMeeting,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := repo.AppendSegments(ctx, rec.Seq, []store.MeetingSegment{{Source: store.SegmentMic, Text: "Hello"}}); err != nil {
		t.Fatal(err)
	}
	tt.SetSize(windowWidth, 900)
	a.navigate("/meetings")
	a.openMeetingDetail("m-close")
	click(t, tt, "Summary")
	if _, ok := tt.Find("Ask about this meeting"); !ok {
		t.Fatalf("no Ask section (%q)", firstTexts(tt))
	}
	if err := tt.ClickControl("Back to Meetings"); err != nil {
		t.Fatalf("%v (%q)", err, firstTexts(tt))
	}
	frames(tt)
	if a.mv.detail != nil {
		t.Fatal("the detail is still open")
	}
}

// TestMeetingFinishingTimerStart: the finishing timer counts from when this
// meeting began finishing, never from an older meeting's end.
func TestMeetingFinishingTimerStart(t *testing.T) {
	a := &app{}
	began := time.Date(2026, 12, 7, 9, 0, 0, 0, time.UTC)
	a.meetSnap = meeting.Snapshot{ID: "m1", State: meeting.StateFinishing, Since: began}
	if got := a.meetingFinishingSince("m1"); !got.Equal(began) {
		t.Fatalf("finishing meeting: %v, want %v", got, began)
	}
	if got := a.meetingFinishingSince("old"); !got.IsZero() {
		t.Fatalf("another meeting left finishing by a crash shows a timer from %v", got)
	}
	a.meetSnap.State = meeting.StateRecording
	if got := a.meetingFinishingSince("m1"); !got.IsZero() {
		t.Fatalf("a recording meeting shows a finishing timer from %v", got)
	}
	// Continue processing on an earlier meeting: its pass runs outside the live meeting.
	again := began.Add(time.Hour)
	a.meetFinishing = func(id string) (time.Time, float64, bool) { return again, 0.42, id == "old" }
	if got := a.meetingFinishingSince("old"); !got.Equal(again) || a.meetingFinishingPercent("old") != 42 {
		t.Fatalf("an earlier meeting's pass: since %v, %d%%", got, a.meetingFinishingPercent("old"))
	}
}

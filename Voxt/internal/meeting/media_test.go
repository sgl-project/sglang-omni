package meeting

import (
	"context"
	"encoding/json"
	"math"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// levels is a timeline at hz, from 0 to end, whose level at t is db(t).
func levels(end time.Duration, hz int, db func(time.Duration) float64) []levelPoint {
	var out []levelPoint
	step := time.Second / time.Duration(hz)
	for t := time.Duration(0); t < end; t += step {
		out = append(out, levelPoint{t, db(t)})
	}
	return out
}

func between(t, a, b time.Duration) bool { return t >= a && t < b }

// A 50-second video in a call is one span; the call's own voices, a
// 20-second clip and the silences around them are none.
func TestMediaSpans(t *testing.T) {
	s := time.Second
	system := levels(120*s, 20, func(t time.Duration) float64 {
		if between(t, 100*s, 104*s) { // a pause in the video
			return -90
		}
		return -25
	})
	others := levels(120*s, 10, func(t time.Duration) float64 {
		switch {
		case between(t, 10*s, 60*s): // a video
			return -25.5
		case between(t, 80*s, 100*s): // a 20-second clip
			return -25
		}
		return -70 // the call's own voices: others hear almost nothing
	})
	got := mediaSpans(system, others)
	if len(got) != 1 || got[0].Start != 10*s || got[0].End != 60*s {
		t.Fatalf("spans %v, want one 10s–60s", got)
	}
	if mediaSpans(system, nil) != nil {
		t.Fatal("no capture.others level, no spans")
	}
}

// A second of the call's voices ends a span; three seconds of silence do
// not, four do.
func TestMediaSpansBreaks(t *testing.T) {
	s := time.Second
	others := func(call func(time.Duration) bool) []levelPoint {
		return levels(100*s, 10, func(t time.Duration) float64 {
			if call(t) {
				return -80
			}
			return -25
		})
	}
	loud := levels(100*s, 20, func(time.Duration) float64 { return -25 })
	if got := mediaSpans(loud, others(func(t time.Duration) bool { return between(t, 40*s, 41*s) })); len(got) != 2 || got[0].End != 40*s || got[1].Start != 41*s {
		t.Errorf("a second of the call: %v, want 0–40s and 41–100s", got)
	}
	if got := mediaSpans(loud, others(func(t time.Duration) bool { return between(t, 40*s, 40*s+400*time.Millisecond) })); len(got) != 1 || got[0].End != 100*s {
		t.Errorf("a blip of the call: %v, want one span", got)
	}
	quiet := func(gap time.Duration) []levelPoint {
		return levels(100*s, 20, func(t time.Duration) float64 {
			if between(t, 40*s, 40*s+gap) {
				return -90
			}
			return -25
		})
	}
	if got := mediaSpans(quiet(3*s), others(func(time.Duration) bool { return false })); len(got) != 1 {
		t.Errorf("3 s of silence: %v, want one span", got)
	}
	if got := mediaSpans(quiet(5*s), others(func(time.Duration) bool { return false })); len(got) != 2 {
		t.Errorf("5 s of silence: %v, want two spans", got)
	}
}

// Only system-track lines at least half inside a zone are a video's; the
// summary hears them as the video and leaves its advertisements out.
func TestMediaLines(t *testing.T) {
	md := Media{Zones: []MediaRange{{10_000, 60_000}}, Ads: []MediaRange{{30_000, 34_000}}}
	cases := []struct {
		src        store.SegmentSource
		start, end int64
		video, ad  bool
	}{
		{store.SegmentSystem, 12_000, 15_000, true, false},
		{store.SegmentMic, 12_000, 15_000, false, false},
		{store.SegmentSystem, 8_000, 11_000, false, false}, // one third inside
		{store.SegmentSystem, 58_000, 61_000, true, false}, // two thirds
		{store.SegmentSystem, 30_000, 34_000, true, true},
		{store.SegmentSystem, 70_000, 72_000, false, false},
	}
	for _, c := range cases {
		if v, a := md.Video(c.src, c.start, c.end), md.Ad(c.src, c.start, c.end); v != c.video || a != c.ad {
			t.Errorf("%s %d–%d: video %v ad %v, want %v %v", c.src, c.start, c.end, v, a, c.video, c.ad)
		}
	}
	segs := []Segment{
		{Source: SourceSystem, Speaker: "s1", Start: 5 * time.Second, End: 8 * time.Second, Text: "Shall we watch it?"},
		{Source: SourceSystem, Speaker: "s2", Start: 12 * time.Second, End: 15 * time.Second, Text: "Children who skip school"},
		{Source: SourceSystem, Speaker: "s4", Start: 30 * time.Second, End: 34 * time.Second, Text: "J.P. Morgan Chase Bank"},
		{Source: SourceMic, Speaker: "me", Start: 40 * time.Second, End: 42 * time.Second, Text: "Pause it"},
	}
	got := mediaRecord(segs, nil, md)
	want := "Speaker 1：Shall we watch it?\n[Video]：Children who skip school\nMe：Pause it"
	if got != want {
		t.Errorf("record\n%s\nwant\n%s", got, want)
	}
	if mediaRecord(segs, nil, Media{}) != TranscriptRecord(segs, nil) {
		t.Error("without zones the record is unchanged")
	}
}

type adsChat struct {
	mu     sync.Mutex
	asked  []string
	answer string
}

func (c *adsChat) Chat(_ context.Context, req llm.Request) (llm.Response, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	last := req.Messages[len(req.Messages)-1].Content
	c.asked = append(c.asked, last)
	if req.Messages[0].Content == adsPrompt {
		return llm.Response{Text: c.answer}, nil
	}
	b, _ := json.Marshal(map[string]any{"transcript_summary": map[string]string{"title": "T", "content": "S"}, "todo_list": []string{}})
	return llm.Response{Text: string(b)}, nil
}

// The zones measured during a meeting are filed with it; the ads are asked
// for among the zone's lines only, and the summary is told about the video.
func TestWriteZones(t *testing.T) {
	m, repo, _ := correctFixture(t,
		store.MeetingSegment{Idx: -1, Source: store.SegmentSystem, Speaker: "s1", StartMS: 1_000, EndMS: 4_000, Text: "Let us watch"},
		store.MeetingSegment{Idx: -1, Source: store.SegmentSystem, Speaker: "s2", StartMS: 12_000, EndMS: 16_000, Text: "Children who skip school"},
		store.MeetingSegment{Idx: -1, Source: store.SegmentSystem, Speaker: "s4", StartMS: 30_000, EndMS: 34_000, Text: "J.P. Morgan Chase Bank"},
		store.MeetingSegment{Idx: -1, Source: store.SegmentMic, Speaker: "me", StartMS: 20_000, EndMS: 22_000, Text: "Pause it"},
	)
	chat := &adsChat{answer: "[2, 99]"}
	m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return chat, nil }
	ctx := context.Background()
	m.writeZones(ctx, "m") // nothing measured: nothing asked
	if len(chat.asked) != 0 {
		t.Fatal("no zones, no request")
	}
	m.zones.put("m", []span{{10 * time.Second, 60 * time.Second}})
	m.writeZones(ctx, "m")
	candidate, _, err := repo.Meeting(ctx, "m")
	if err != nil {
		t.Fatal(err)
	}
	if md := ParseMedia(candidate.Media); len(md.Candidates) != 1 || len(md.Zones) != 0 || len(chat.asked) != 0 {
		t.Fatalf("unconfirmed media must not change speakers or call the model: %s", candidate.Media)
	}
	if err := m.ConfirmZone(ctx, "m", 10000); err != nil {
		t.Fatal(err)
	}
	if len(chat.asked) != 2 || strings.Contains(chat.asked[0], "Let us watch") || strings.Contains(chat.asked[0], "Pause it") {
		t.Fatalf("asked %q, want only the zone's system lines", chat.asked)
	}
	mt, _, err := repo.Meeting(ctx, "m")
	if err != nil {
		t.Fatal(err)
	}
	md := ParseMedia(mt.Media)
	if len(md.Zones) != 1 || md.Zones[0] != (MediaRange{10_000, 60_000}) || len(md.Ads) != 1 || md.Ads[0] != (MediaRange{30_000, 34_000}) {
		t.Fatalf("stored %s", mt.Media)
	}
	if err := repo.UpdateMeeting(ctx, mt); err != nil {
		t.Fatal(err)
	}
	if again, _, _ := repo.Meeting(ctx, "m"); again.Media != mt.Media {
		t.Fatal("UpdateMeeting must leave the zones")
	}
	if err := m.GenerateMeetingSummary(ctx, "m"); err != nil {
		t.Fatal(err)
	}
	prompt := chat.asked[len(chat.asked)-1]
	if !strings.Contains(prompt, videoRule) || !strings.Contains(prompt, "[Video]：Children who skip school") || strings.Contains(prompt, "Chase") {
		t.Errorf("summary prompt:\n%s", prompt)
	}
}

// A user's dismissal wins over an advertisement response already in flight.
type pendingAdsChat struct{ entered, release chan struct{} }

func (c *pendingAdsChat) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	if req.Messages[0].Content != adsPrompt {
		return llm.Response{Text: `{"transcript_summary":{"title":"T","content":"S"},"todo_list":[]}`}, nil
	}
	close(c.entered)
	select {
	case <-c.release:
		return llm.Response{Text: "[0]"}, nil
	case <-ctx.Done():
		return llm.Response{}, ctx.Err()
	}
}

func TestDismissZoneSurvivesPendingAds(t *testing.T) {
	m, repo, _ := correctFixture(t, store.MeetingSegment{Idx: -1, Source: store.SegmentSystem, StartMS: 12000, EndMS: 15000, Text: "Buy this product"})
	chat := &pendingAdsChat{make(chan struct{}), make(chan struct{})}
	m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return chat, nil }
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	m.zones.put("m", []span{{10 * time.Second, 60 * time.Second}})
	m.writeZones(ctx, "m")
	done := make(chan error, 1)
	go func() { done <- m.ConfirmZone(ctx, "m", 10000) }()
	select {
	case <-chat.entered:
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	if err := m.DismissZone(ctx, "m", 10000); err != nil {
		t.Fatal(err)
	}
	close(chat.release)
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	mt, _, err := repo.Meeting(ctx, "m")
	if err != nil {
		t.Fatal(err)
	}
	md := ParseMedia(mt.Media)
	if len(md.Zones) != 0 || len(md.Ads) != 0 || len(md.Candidates) != 0 {
		t.Fatalf("dismissed zone restored by late ads: %s", mt.Media)
	}
	if err := m.ConfirmZone(ctx, "m", 10000); err != nil {
		t.Fatal(err)
	}
}

// A loud video cannot prove that remote participants stopped speaking.
func TestMixedAudioStaysUnconfirmed(t *testing.T) {
	m, repo, chat := correctFixture(t, store.MeetingSegment{Idx: -1, Source: store.SegmentSystem, Speaker: "s1", StartMS: 20000, EndMS: 22000, Text: "I will send the report tomorrow"})
	videoDB, callDB := -20.0, -25.0
	systemDB := 10 * math.Log10(math.Pow(10, videoDB/10)+math.Pow(10, callDB/10))
	sys := levels(60*time.Second, 20, func(time.Duration) float64 { return systemDB })
	other := levels(60*time.Second, 10, func(time.Duration) float64 { return videoDB })
	m.zones.put("m", mediaSpans(sys, other))
	ctx := context.Background()
	m.writeZones(ctx, "m")
	mt, segs, err := repo.Meeting(ctx, "m")
	if err != nil {
		t.Fatal(err)
	}
	md := ParseMedia(mt.Media)
	if len(md.Candidates) != 1 || md.Video(store.SegmentSystem, 20000, 22000) {
		t.Fatalf("mixed audio applied automatically: %s", mt.Media)
	}
	record := mediaRecord(chronologicalTranscript(segs), nil, md)
	if strings.Contains(record, videoLabel) || !strings.Contains(record, "Speaker 1") {
		t.Fatalf("lost remote speaker: %s", record)
	}
	if err := m.GenerateMeetingSummary(ctx, "m"); err != nil {
		t.Fatal(err)
	}
	if len(chat.reqs) == 0 {
		t.Fatal("no summary request")
	}
	for _, msg := range chat.reqs[len(chat.reqs)-1].Messages {
		if strings.Contains(msg.Content, videoRule) {
			t.Fatal("unconfirmed video changed the summary rules")
		}
	}
}

type pendingVideoSummary struct{ entered, release chan struct{} }

func (c *pendingVideoSummary) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	if strings.Contains(req.Messages[len(req.Messages)-1].Content, videoRule) {
		close(c.entered)
		select {
		case <-c.release:
		case <-ctx.Done():
			return llm.Response{}, ctx.Err()
		}
		return llm.Response{Text: `{"transcript_summary":{"title":"Old","content":"Stale video summary"},"todo_list":[]}`}, nil
	}
	return llm.Response{Text: `{"transcript_summary":{"title":"New","content":"Participant discussion"},"todo_list":[]}`}, nil
}

func TestDismissZoneRejectsPendingSummary(t *testing.T) {
	m, repo, _ := correctFixture(t, store.MeetingSegment{Idx: -1, Source: store.SegmentSystem, Speaker: "s1", StartMS: 12000, EndMS: 15000, Text: "Send the report tomorrow"})
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	mt, _, err := repo.Meeting(ctx, "m")
	if err != nil {
		t.Fatal(err)
	}
	if err := m.saveMedia(ctx, mt.Seq, Media{Zones: []MediaRange{{10000, 60000}}}); err != nil {
		t.Fatal(err)
	}
	chat := &pendingVideoSummary{make(chan struct{}), make(chan struct{})}
	m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return chat, nil }
	done := make(chan error, 1)
	go func() { done <- m.GenerateMeetingSummary(ctx, "m") }()
	select {
	case <-chat.entered:
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	if err := m.DismissZone(ctx, "m", 10000); err != nil {
		t.Fatal(err)
	}
	close(chat.release)
	select {
	case err := <-done:
		if err == nil {
			t.Fatal("stale summary was accepted")
		}
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	after, _, err := repo.Meeting(ctx, "m")
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(after.Summary, "Stale") || !strings.Contains(after.Summary, "Participant discussion") {
		t.Fatalf("old summary overwrote dismissal: %s", after.Summary)
	}
}

package meeting

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

// TestLiveCaptionsFollowSentencePieces: the stream re-recognises the open
// sentence each second (voxtnew-ane) and may reword its start. Captions
// commit at pieces, so no line repeats the previous one, and the live line
// is the open sentence.
func TestLiveCaptionsFollowSentencePieces(t *testing.T) {
	const rate = 16000
	fs := &liveFakeStreamer{}
	var lines []Segment
	live := Live{Clock: time.Now, Streamer: fs, Req: asr.StreamRequest{SampleRate: rate}, Source: SourceSystem,
		PieceCommits: true, OnCommit: func(s Segment) { lines = append(lines, s) }}
	ctx := context.Background()
	if err := live.Open(ctx); err != nil {
		t.Fatal(err)
	}
	st := fs.streams[0]
	push := func(pcm []byte) {
		t.Helper()
		if err := live.Push(ctx, pcm); err != nil {
			t.Fatal(err)
		}
	}
	// 9 s without a pause: the captions' own rules would commit at 8 s.
	st.partial = "今天下午三点开会讨论产品"
	for range 9 {
		push(speechPCM(time.Second, rate))
	}
	// The next refresh hears the whole sentence and rewords its start.
	st.partial = "今天下午四点开会讨论产品发布"
	push(speechPCM(time.Second, rate))
	if live.LiveText() != "今天下午四点开会讨论产品发布" || len(lines) != 0 {
		t.Fatalf("speaking %q, lines %+v; want the whole open sentence, none committed", live.LiveText(), lines)
	}
	st.events <- piece("今天下午四点开会讨论产品发布。", 10*time.Second)
	st.partial = "今天下午四点开会讨论产品发布。请把纪要"
	push(speechPCM(time.Second, rate))
	st.events <- piece("今天下午四点开会讨论产品发布。请把纪要发给大家。", 13*time.Second)
	st.partial = "今天下午四点开会讨论产品发布。请把纪要发给大家。"
	push(speechPCM(2*time.Second, rate))
	push(silencePCM(time.Second, rate))
	want := []string{"今天下午四点开会讨论产品发布。", "请把纪要发给大家。"}
	if len(lines) != len(want) {
		t.Fatalf("lines %+v, want %q", lines, want)
	}
	for i, w := range want {
		if lines[i].Text != w || lines[i].Source != SourceSystem {
			t.Errorf("line %d: %+v, want %q", i, lines[i], w)
		}
	}
	if lines[0].Start != 0 || lines[0].End != 10*time.Second || lines[1].Start != 10*time.Second || lines[1].End != 13*time.Second {
		t.Errorf("lines over %v–%v and %v–%v, want the pieces' 0–10 s and 10–13 s", lines[0].Start, lines[0].End, lines[1].Start, lines[1].End)
	}
	if strings.Contains(lines[1].Text, "开会") {
		t.Errorf("the second line repeats the first: %q", lines[1].Text)
	}
}

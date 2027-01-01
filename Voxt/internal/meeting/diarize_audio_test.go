package meeting

import (
	"context"
	"encoding/binary"
	"math"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
)

type stubDiarizer struct {
	calls int
	fn    func(call int, req asr.FileRequest) asr.Result
}

func (s *stubDiarizer) ID() string { return "stub-diarizer" }
func (s *stubDiarizer) Caps() asr.Caps {
	return asr.Caps{File: true}
}
func (s *stubDiarizer) Diarize(_ context.Context, req asr.FileRequest) (asr.Result, error) {
	s.calls++
	return s.fn(s.calls, req), nil
}

func TestMTDSpeakerNormalizationAcrossProviders(t *testing.T) {
	cases := map[string]string{
		"S01":        "s1",
		"S12":        "s12",
		"SPEAKER_00": "s1",
		"SPEAKER_01": "s2",
		"speaker_2":  "s2",
		"1":          "s1",
		"A":          "s1",
		"B":          "s2",
		"me":         "",
		"S00":        "",
		"unknown":    "",
	}
	for in, want := range cases {
		if got := mtdSpeaker(in); got != want {
			t.Fatalf("mtdSpeaker(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestDiarizeAudioChunksAndAnchorsSpeakers(t *testing.T) {
	// Generate 2m20s of non-silent 16kHz PCM so PlanChunks splits into 2 chunks with overlap.
	rate := 16000
	samples := 140 * rate
	pcm := make([]byte, samples*2)
	for i := 0; i < samples; i++ {
		v := int16(6000 * math.Sin(2*math.Pi*440*float64(i)/float64(rate)))
		binary.LittleEndian.PutUint16(pcm[i*2:], uint16(v))
	}
	d := &stubDiarizer{
		fn: func(call int, _ asr.FileRequest) asr.Result {
			if call == 1 {
				return asr.Result{
					Segments: []asr.SpeakerSegment{
						{Start: 1 * time.Second, End: 10 * time.Second, Speaker: "S01", Text: "Opening agenda review"},
						{Start: 118 * time.Second, End: 120 * time.Second, Speaker: "S02", Text: "Ship phase two today"},
					},
				}
			}
			// Chunk 2 flips speaker numbers locally (S01 repeats S02's overlap line!)
			return asr.Result{
				Segments: []asr.SpeakerSegment{
					{Start: 0, End: 1 * time.Second, Speaker: "S01", Text: "Ship phase two today"},
					{Start: 2 * time.Second, End: 8 * time.Second, Speaker: "S01", Text: "Confirm anchor stays on speaker two"},
				},
			}
		},
	}
	segs, err := DiarizeAudio(context.Background(), d, asr.FileRequest{}, rate, pcm)
	if err != nil {
		t.Fatalf("DiarizeAudio: %v", err)
	}
	if d.calls < 2 {
		t.Fatalf("expected >=2 diarizer chunks for 140s audio, got %d", d.calls)
	}
	last := segs[len(segs)-1]
	if last.Speaker != "s2" {
		t.Fatalf("expected anchored speaker s2 after chunk boundary flip, got %q (all=%+v)", last.Speaker, segs)
	}
}

type stubSummaryChat struct {
	calls int
	fn    func(call int, req llm.Request) (llm.Response, error)
}

func (s *stubSummaryChat) Chat(_ context.Context, req llm.Request) (llm.Response, error) {
	s.calls++
	return s.fn(s.calls, req)
}

func TestSummarizeWholeMeetingFirst(t *testing.T) {
	chat := &stubSummaryChat{
		fn: func(_ int, _ llm.Request) (llm.Response, error) {
			return llm.Response{
				Text: `{"title":"Phase 2 Sync","body":"Agreed on KotoCore primitives.","todos":["Run acoustic eval"]}`,
			}, nil
		},
	}
	sum, err := Summarize(context.Background(), chat, SummarizeOptions{
		Transcript: "Speaker 1：Let's prioritize KotoCore.\nSpeaker 2：Agreed.",
		Duration:   15 * time.Minute,
	})
	if err != nil {
		t.Fatalf("Summarize: %v", err)
	}
	if chat.calls != 1 {
		t.Fatalf("expected single whole-meeting request, got %d", chat.calls)
	}
	if sum.Title != "Phase 2 Sync" || len(sum.Todos) != 1 || sum.Todos[0] != "Run acoustic eval" {
		t.Fatalf("unexpected summary: %+v", sum)
	}
}

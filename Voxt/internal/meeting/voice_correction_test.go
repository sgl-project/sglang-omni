package meeting

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// Hold the encoder until remote correction starts. Neither the raw text nor
// the temporary speaker number may reach the summary.
func TestVoiceCorrectionOverlap(t *testing.T) {
	for _, mode := range []string{"independent", "standard", "retry", "local opt-out"} {
		t.Run(mode, func(t *testing.T) {
			ctx, cfg, repo, mt, chat := overlapFixture(t, 2, 145, []string{"mic line"}, nil)
			cfg.Context = nil
			cfg.Settings = func() settings.Meeting { return settings.Meeting{Speakers: true} }
			cfg.LLMIsLocal = func(string) bool { return mode == "local opt-out" }
			get := cfg.ASR
			cfg.ASR = func(ctx context.Context, src Source) (TrackASR, error) {
				ta, err := get(ctx, src)
				ta.Lang = "zh"
				return ta, err
			}
			cfg.Diarizer = func(context.Context) (asr.Diarizer, error) {
				return &seqDiarizer{results: []asr.Result{
					{Segments: []asr.SpeakerSegment{{Speaker: "S01", End: 4 * time.Second, Text: "Box first"}}},
					{Segments: []asr.SpeakerSegment{{Speaker: "S02", Start: 2 * time.Second, End: 6 * time.Second, Text: "Box last"}}},
				}}, nil
			}
			started := make(chan struct{})
			matched := make(chan struct{})
			model := &VoiceModel{consent: ctx, independentChinese: mode != "standard", encode: func(ctx context.Context, audio [][]byte) ([]voiceVector, error) {
				defer close(matched)
				if mode != "local opt-out" {
					select {
					case <-started:
					case <-time.After(5 * time.Second):
						t.Error("remote correction waited for the encoder")
					}
				}
				return []voiceVector{{1}, {1}}, nil
			}}
			cfg.VoiceModel = func() *VoiceModel { return model }
			requests := 0
			client := captionChat(func(ctx context.Context, req llm.Request) (llm.Response, error) {
				text := req.Messages[len(req.Messages)-1].Content
				if len(req.Messages) == 1 {
					select {
					case <-matched:
					default:
						t.Error("summary started before voice matching")
					}
					if !strings.Contains(text, "Speaker 1：Voxt first") || !strings.Contains(text, "Speaker 1：Voxt last") {
						t.Error("summary missing corrected text or matched speaker")
					}
					return llm.Response{Text: "Meeting summary"}, nil
				}
				if strings.Contains(text, "Box last") {
					requests++
					if requests == 1 {
						close(started)
						if mode == "retry" {
							return llm.Response{}, errors.New("temporary error")
						}
						if mode == "local opt-out" {
							select {
							case <-matched:
							default:
								t.Error("local overlap disabled")
							}
						}
					}
				}
				return chat.Chat(ctx, req)
			})
			cfg.LLM = func(context.Context, string) (SummaryChat, error) { return client, nil }
			done := make(chan struct{}, 1)
			cfg.Updated = func(string) { done <- struct{}{} }
			m := NewManager(cfg)
			m.id, m.seq, m.mode, m.state = mt.ID, mt.Seq, ModeMeeting, StateRecording
			m.timeline = newTimeline(time.Now, time.Now().Add(-145*time.Second))
			if err := m.Finish(ctx, mt.ID); err != nil {
				t.Fatal(err)
			}
			select {
			case <-done:
			case <-time.After(10 * time.Second):
				t.Fatal("no summary")
			}
			m.compressing.Wait()
			saved, rows, err := repo.Meeting(ctx, mt.ID)
			want := 1
			if mode == "retry" {
				want++
			}
			if err != nil || saved.Summary == "" || len(rows) != 3 || requests != want {
				t.Fatalf("rows %v requests %d err %v", rows, requests, err)
			}
		})
	}
}

// A manager may still hold work from a live meeting when another
// recording is reprocessed. Never send that recording to its corrector.
func TestVoiceCorrectionScope(t *testing.T) {
	for _, mode := range []string{"other meeting", "automatic summary off"} {
		t.Run(mode, func(t *testing.T) {
			ctx, cfg, _, mt, chat := overlapFixture(t, 2, 145, []string{"local"}, nil)
			cfg.Settings = func() settings.Meeting {
				return settings.Meeting{Speakers: true, NoAutoSummary: mode == "automatic summary off"}
			}
			o := &correctionOverlap{meeting: mt.ID, fixed: map[string]string{}}
			if mode == "other meeting" {
				o.meeting = "another"
			}
			cfg.correctOverlap = o
			cfg.Diarizer = func(context.Context) (asr.Diarizer, error) {
				return &seqDiarizer{results: []asr.Result{
					{Segments: []asr.SpeakerSegment{{Speaker: "S01", End: 4 * time.Second, Text: "first"}}},
					{Segments: []asr.SpeakerSegment{{Speaker: "S02", Start: 2 * time.Second, End: 6 * time.Second, Text: "last"}}},
				}}, nil
			}
			cfg.VoiceModel = func() *VoiceModel {
				return &VoiceModel{consent: ctx, encode: func(context.Context, [][]byte) ([]voiceVector, error) {
					return []voiceVector{{1}, {1}}, nil
				}}
			}
			if err := FinalizePass(ctx, cfg, mt, nil); err != nil {
				t.Fatal(err)
			}
			o.take()
			if got := chat.requested(); len(got) != 0 {
				t.Fatalf("unexpected corrections %v", got)
			}
		})
	}
}

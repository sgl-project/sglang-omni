package meeting

import (
	"context"
	"errors"
	"slices"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestFillSpeakerLabelsWithoutRetranscription(t *testing.T) {
	for _, mode := range []string{"save", "cancel", "revoked", "disabled", "named", "edit", "rename", "translate", "expired", "failed", "timeout", "no evidence"} {
		t.Run(mode, func(t *testing.T) {
			ctx, cfg, repo, mt, _ := overlapFixture(t, 2, 15, nil, nil)
			mt.AudioUntil = time.Now().Add(time.Hour)
			mt.Summary = "untouched"
			if err := repo.UpdateMeeting(ctx, mt); err != nil {
				t.Fatal(err)
			}
			if err := repo.SetMeetingSummary(ctx, mt.ID, mt.Title, mt.Summary); err != nil {
				t.Fatal(err)
			}
			data := []store.MeetingSegment{
				{Idx: 0, Source: store.SegmentMic, Speaker: "me", EndMS: 2000, Final: true, Text: "local"},
				{Idx: 1, Source: store.SegmentSystem, Speaker: "s8", StartMS: 0, EndMS: 3000, Text: "first", Final: true},
				{Idx: 2, Source: store.SegmentSystem, Speaker: "s8", StartMS: 4000, EndMS: 7000, Text: "second", Final: true},
				{Idx: 3, Source: store.SegmentSystem, StartMS: 7000, EndMS: 10000, Text: "edited text", Translation: "译文", Final: true},
				{Idx: 4, Source: store.SegmentSystem, StartMS: 11000, EndMS: 14000, Text: "unconfirmed"},
			}
			if err := repo.AppendSegments(ctx, mt.Seq, data); err != nil {
				t.Fatal(err)
			}
			if mode == "named" {
				if err := repo.RenameSpeakers(ctx, mt.ID, map[string]string{"s8": "Pat"}); err != nil {
					t.Fatal(err)
				}
			}
			before, want, err := repo.Meeting(ctx, mt.ID)
			if err != nil {
				t.Fatal(err)
			}
			cfg.ASR = func(context.Context, Source) (TrackASR, error) { t.Fatal("ASR requested"); return TrackASR{}, nil }
			cfg.Diarizer = func(context.Context) (asr.Diarizer, error) { t.Fatal("diarizer requested"); return nil, nil }
			consent, revoke := context.WithCancel(ctx)
			defer revoke()
			calls := 0
			var encodeCtx context.Context
			model := &VoiceModel{consent: consent, encode: func(encoding context.Context, audio [][]byte) ([]voiceVector, error) {
				calls++
				encodeCtx = encoding
				if _, ok := encoding.Deadline(); !ok {
					t.Fatal("unbounded encoder")
				}
				if mode == "timeout" {
					return nil, context.DeadlineExceeded
				}
				if len(audio) != 3 {
					t.Fatalf("got %d inputs", len(audio))
				}
				if mode == "failed" {
					return nil, errors.New("encoder failed")
				}
				if mode == "no evidence" {
					return []voiceVector{{1}, {1}, {0, 1}}, nil
				}
				return []voiceVector{{1}, {1}, {1}}, nil
			}}
			if mode != "disabled" {
				cfg.VoiceModel = func() *VoiceModel { return model }
			}
			m := NewManager(cfg)
			n, err := m.FillSpeakers(ctx, mt.ID, func(preview []SpeakerSuggestion) bool {
				if encodeCtx.Err() == nil {
					t.Fatal("encoding budget still active during review")
				}
				if !slices.Equal(preview, []SpeakerSuggestion{{StartMS: 7000, Speaker: "s8"}}) {
					t.Fatalf("bad preview %+v", preview)
				}
				_, still, readErr := repo.Meeting(ctx, mt.ID)
				if readErr != nil || !slices.Equal(still, want) {
					t.Fatal("write before confirmation")
				}
				var op error
				switch mode {
				case "save":
					want[3].Speaker = "s8"
				case "cancel":
					return false
				case "revoked":
					revoke()
				case "rename":
					op = repo.RenameSpeakers(ctx, mt.ID, map[string]string{"s8": "Pat"})
					before.Speakers = `{"s8":"Pat"}`
				case "edit":
					op = repo.UpdateSegmentTexts(ctx, mt.Seq, map[int]string{3: "new edit"})
					want[3].Text = "new edit"
				case "translate":
					op = repo.UpdateSegmentTranslation(ctx, mt.Seq, 3, "new translation")
					want[3].Speaker = "s8"
					want[3].Translation = "new translation"
				case "expired":
					before.Audio = ""
					op = repo.UpdateMeeting(ctx, before)
				default:
					t.Fatalf("unexpected confirmation %s", mode)
				}
				if op != nil {
					t.Fatal(op)
				}
				return true
			})
			if mode == "timeout" && !errors.Is(err, context.DeadlineExceeded) {
				t.Fatal("lost deadline error", err)
			}
			if mode == "save" || mode == "translate" {
				if err != nil || n != 1 {
					t.Fatalf("saved %d err=%v", n, err)
				}
			} else if n != 0 || (err == nil) != (mode == "no evidence") {
				t.Fatalf("unexpected n=%d err=%v", n, err)
			}
			if (calls == 0) != (mode == "named" || mode == "disabled") {
				t.Fatalf("calls=%d", calls)
			}
			after, got, err := repo.Meeting(ctx, mt.ID)
			if err != nil || after != before || !slices.Equal(got, want) {
				t.Fatalf("meeting=%+v want=%+v rows=%+v want=%+v err=%v", after, before, got, want, err)
			}
		})
	}
}

func TestReconcileVoiceConflicts(t *testing.T) {
	for _, mode := range []string{"split", "shared batch", "overlap", "weak chain", "single vote"} {
		t.Run(mode, func(t *testing.T) {
			var groups []voiceGroup
			var rows []Segment
			var vectors []voiceVector
			labels := map[int]string{}
			for i := range 6 {
				id := []string{"s1", "s2", "s3"}[i/2]
				rows = append(rows, voiceTurn(i, id, i*4, i*4+3))
				groups = append(groups, voiceGroup{batch: i, chunk: i, id: id, rows: []int{i}})
				labels[i] = id
				v := voiceVector{1}
				if id == "s2" {
					v = voiceVector{0.8, 0.6}
				}
				if id == "s3" {
					v = voiceVector{0, 0, 1}
					if mode == "weak chain" {
						v = voiceVector{0.28, 0.96}
					}
				}
				vectors = append(vectors, v)
			}
			if mode == "shared batch" {
				groups[2].batch = 1
			}
			if mode == "overlap" {
				rows[2].Start = 6 * time.Second
			}
			if mode == "single vote" {
				groups = groups[:3]
			}
			reconcileVoices(labels, rows, groups, vectors)
			if (labels[2] == "s1") != (mode == "split") || labels[4] != "s3" {
				t.Fatalf("bad merge %v", labels)
			}
		})
	}
}

func TestFillSpeakerLongRecording(t *testing.T) {
	var rows []Segment
	for i := range 600 {
		rows = append(rows, voiceTurn(0, "s2", 2*i, 2*i+2))
	}
	rows = append(rows, voiceTurn(0, "s1", 1200, 1202), voiceTurn(0, "", 1202, 1204))
	model := VoiceModel{consent: t.Context(), encode: func(_ context.Context, audio [][]byte) ([]voiceVector, error) {
		if len(audio) != 14 {
			t.Fatalf("expected 12 examples, 1 rival and 1 blank, got %d", len(audio))
		}
		vectors := make([]voiceVector, len(audio))
		for i := range vectors {
			vectors[i][0] = 1
		}
		vectors[12] = voiceVector{0, 1}
		return vectors, nil
	}}
	got, err := model.fillKnown(t.Context(), rows, make([]byte, 1204*asr.BytesPerSecond))
	if err != nil || len(got) != 1 || got[601] != "s2" {
		t.Fatalf("got %v err=%v", got, err)
	}
}

func TestFillSpeakerIndividualRival(t *testing.T) {
	rows := []Segment{voiceTurn(0, "s1", 0, 3), voiceTurn(0, "s1", 3, 6), voiceTurn(0, "s2", 6, 9), voiceTurn(0, "s2", 9, 12), voiceTurn(0, "", 12, 15)}
	model := VoiceModel{consent: t.Context(), encode: func(context.Context, [][]byte) ([]voiceVector, error) {
		// The s2 centroid is far away but a single s2 line matches exactly.
		return []voiceVector{{1}, {1}, {1}, {0, 1}, {1}}, nil
	}}
	got, err := model.fillKnown(t.Context(), rows, make([]byte, 15*asr.BytesPerSecond))
	if err != nil || len(got) != 0 {
		t.Fatalf("ambiguous identity %v err=%v", got, err)
	}
}

func TestShortSpeakerRequiresIndividualApproval(t *testing.T) {
	for _, mode := range []string{"skip", "one", "cancel", "mic", "revoked", "mixed"} {
		t.Run(mode, func(t *testing.T) {
			ctx, cfg, repo, mt, _ := overlapFixture(t, 2, 18, nil, nil)
			data := []store.MeetingSegment{
				{Idx: 0, Source: store.SegmentSystem, StartMS: 0, EndMS: 3000, Text: "first", Speaker: "s4", Final: true},
				{Idx: 1, Source: store.SegmentSystem, StartMS: 3000, EndMS: 6000, Text: "second", Speaker: "s4", Final: true},
				{Idx: 2, Source: store.SegmentSystem, StartMS: 6000, EndMS: 9000, Text: "third", Speaker: "s9", Final: true},
				{Idx: 3, Source: store.SegmentSystem, StartMS: 9000, EndMS: 10000, Text: "  对  \n 啊 ", Final: true},
				{Idx: 4, Source: store.SegmentSystem, StartMS: 11000, EndMS: 12000, Text: "是", Final: true},
			}
			if mode == "mic" {
				data = append(data, store.MeetingSegment{Idx: 5, Source: store.SegmentMic, StartMS: 9500, EndMS: 12000, Speaker: "me", Text: "ok", Final: true})
			}
			if mode == "mixed" {
				data = append(data, store.MeetingSegment{Idx: 5, Source: store.SegmentSystem, StartMS: 13000, EndMS: 16000, Text: "long", Final: true})
			}
			if err := repo.AppendSegments(ctx, mt.Seq, data); err != nil {
				t.Fatal(err)
			}
			_, want, err := repo.Meeting(ctx, mt.ID)
			if err != nil {
				t.Fatal(err)
			}
			if !CanFillSpeakers(mt, data) {
				t.Fatal("short suggestion not offered")
			}
			consent, revoke := context.WithCancel(ctx)
			defer revoke()
			model := &VoiceModel{consent: consent, encode: func(_ context.Context, audio [][]byte) ([]voiceVector, error) {
				if mode == "mic" || len(audio) < 5 {
					t.Fatalf("unexpected audio %d", len(audio))
				}
				out := make([]voiceVector, len(audio))
				for i := range out {
					out[i] = voiceVector{1}
				}
				out[2] = voiceVector{0, 1}
				return out, nil
			}}
			cfg.VoiceModel = func() *VoiceModel { return model }
			n, err := NewManager(cfg).FillSpeakers(ctx, mt.ID, func(p []SpeakerSuggestion) bool {
				if len(p) < 2 || !p[0].Short || p[0].Approved || p[0].Excerpt != "对 啊" || p[0].Speaker != "s4" || p[1].Approved {
					t.Fatalf("bad preview %+v", p)
				}
				if mode == "mixed" {
					want[5].Speaker = "s4"
					return true
				}
				if mode == "skip" {
					p[0].Short = false
					return true
				}
				p[0].Approved = true
				p[0].Speaker = "s42"
				if mode == "one" {
					want[3].Speaker = "s4"
				}
				if mode == "revoked" {
					revoke()
				}
				return mode != "cancel"
			})
			_, got, readErr := repo.Meeting(ctx, mt.ID)
			if readErr != nil || !slices.Equal(got, want) {
				t.Fatalf("unexpected rows %+v %v", got, readErr)
			}
			if mode == "one" || mode == "mixed" {
				if n != 1 || err != nil {
					t.Fatal(n, err)
				}
			} else if n != 0 || (mode == "mic" && err != nil) || (mode != "mic" && !errors.Is(err, context.Canceled)) {
				t.Fatal(n, err)
			}
		})
	}
}

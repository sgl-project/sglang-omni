package meeting

import (
	"bytes"
	"context"
	"errors"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

func TestIndependentVoiceWindows(t *testing.T) {
	for _, tc := range []string{"matching", "failure", "revoked", "standard", "english", "disabled", "unlabeled"} {
		t.Run(tc, func(t *testing.T) {
			ctx, cfg, repo, mt, _ := overlapFixture(t, 2, 145, []string{"local"}, nil)
			cfg.Settings = func() settings.Meeting { return settings.Meeting{Speakers: true} }
			cfg.Privacy = func() settings.Privacy { return settings.Privacy{KeepHistory: true, KeepAudio: true} }
			get := cfg.ASR
			cfg.ASR = func(ctx context.Context, src Source) (TrackASR, error) {
				ta, err := get(ctx, src)
				if src == SourceSystem {
					ta.Lang = "zh-Hans"
					if tc == "english" {
						ta.Lang = "en"
					}
					ta.Prompt = "custom context"
					ta.Hints = []string{"term"}
				}
				return ta, err
			}
			d := &seqDiarizer{results: []asr.Result{
				{Segments: []asr.SpeakerSegment{
					{Speaker: "S01", End: 4 * time.Second, Text: "甲的开场"},
					{Speaker: "S02", Start: 5 * time.Second, End: 9 * time.Second, Text: "乙回答"},
				}},
				{Segments: []asr.SpeakerSegment{
					{Speaker: "S01", Start: 2 * time.Second, End: 5 * time.Second, Text: "另一段发言"},
					{Speaker: "S02", Start: 6 * time.Second, End: 9 * time.Second, Text: "会议结尾"},
				}},
			}}
			if tc == "unlabeled" {
				d.results[1].Segments = []asr.SpeakerSegment{{End: 11120 * time.Millisecond, Text: "整段缺号"}}
			}
			cfg.Diarizer = func(context.Context) (asr.Diarizer, error) { return d, nil }
			consent, stop := context.WithCancel(ctx)
			defer stop()
			calls := 0
			model := &VoiceModel{consent: consent, independentChinese: tc != "standard", encode: func(_ context.Context, audio [][]byte) ([]voiceVector, error) {
				calls++
				if len(audio) != 4 {
					t.Fatal("mixed, anonymous, or duplicate input", len(audio))
				}
				if tc == "failure" {
					return nil, errors.New("encoder unavailable")
				}
				if tc == "revoked" {
					stop()
				}
				return []voiceVector{{1}, {0, 1}, {0, 1}, {1}}, nil
			}}
			if tc != "disabled" {
				cfg.VoiceModel = func() *VoiceModel { return model }
			}
			var warnings []string
			cfg.Warn = func(msg string) { warnings = append(warnings, msg) }
			if err := NewManager(cfg).Reprocess(ctx, mt.ID); err != nil {
				t.Fatal(err)
			}
			if len(d.requests) != 2 {
				t.Fatal("unexpected extra decode", len(d.requests))
			}
			independent := tc != "standard" && tc != "english" && tc != "disabled"
			for i, r := range d.requests {
				prefix := mossPrompt + "\ncustom context"
				if !strings.HasPrefix(r.Prompt, prefix) || !slices.Equal(r.Hints, []string{"term"}) {
					t.Fatal("lost user context", r.Prompt)
				}
				if i == 0 || independent {
					if r.Prompt != prefix {
						t.Fatal("leaked earlier transcript", r.Prompt)
					}
				} else if !strings.Contains(r.Prompt, "[S02] 乙回答") {
					t.Fatal("missing carry")
				}
			}
			_, stored, err := repo.Meeting(ctx, mt.ID)
			remote := labeledSystemTrack(stored)
			if err != nil {
				t.Fatal(err)
			}
			if tc == "unlabeled" {
				if calls != 0 || len(remote) != 3 || remote[2].Text != "整段缺号" || remote[2].Speaker != "" {
					t.Fatal("claimed anonymous window", remote)
				}
				return
			}
			want := []string{"s1", "s2", "s2", "s1"}
			if tc == "failure" || tc == "revoked" {
				want = []string{"s1", "s2", "", ""}
				if !strings.Contains(strings.Join(warnings, " "), "blank") {
					t.Fatal("missing fallback warning", warnings)
				}
			}
			if tc == "disabled" {
				want = []string{"s1", "s2", "s1", "s2"}
			}
			if len(remote) != 4 || calls != 1 && tc != "disabled" || tc == "disabled" && calls != 0 {
				t.Fatal("unexpected call or row count", calls, len(remote))
			}
			for i, r := range remote {
				if r.Text != d.results[i/2].Segments[i%2].Text || r.Speaker != want[i] {
					t.Fatalf("row %d: %+v, want %s", i, r, want[i])
				}
			}
		})
	}
}

func TestVoiceIndependentOverlap(t *testing.T) {
	d := &seqDiarizer{results: []asr.Result{
		{Segments: []asr.SpeakerSegment{{Speaker: "S01", End: 4 * time.Second, Text: "first person"}, {Speaker: "S02", Start: 134 * time.Second, End: 135 * time.Second, Text: "ending words"}}},
		{Segments: []asr.SpeakerSegment{{Speaker: "S01", Start: 120 * time.Millisecond, End: 1100 * time.Millisecond, Text: "ending words"}, {Speaker: "S01", Start: 2 * time.Second, End: 4 * time.Second, Text: "same person"}, {Speaker: "S02", Start: 4 * time.Second, End: 6 * time.Second, Text: "unconfirmed voice"}}},
	}}
	rate := asr.SampleRate
	rows, err := diarizeTrack(t.Context(), SourceSystem, d, asr.FileRequest{Lang: "zh"}, rate, make([]byte, 145*asr.BytesPerSecond), []vad.Segment{{End: rate * 145}}, true, nil)
	if err != nil || len(rows) != 4 || rows[2].Speaker != "s2" || rows[3].Speaker != "s3" {
		t.Fatalf("overlap: %+v %v", rows, err)
	}
}

func TestVoiceReadOnlyClips(t *testing.T) {
	pcm := make([]byte, 24*asr.BytesPerSecond)
	for i := range pcm {
		pcm[i] = byte(i % 251)
	}
	before := slices.Clone(pcm)
	const b = asr.BytesPerSecond
	rows := []Segment{voiceTurn(0, "s1", 0, 3), voiceTurn(0, "s1", 2, 4), voiceTurn(1, "s2", 4, 8), voiceTurn(1, "", 8, 10), voiceTurn(1, "s2", 10, 24)}
	groups, probes, err := voiceGroups(rows, pcm, false)
	if err != nil {
		t.Fatal(err)
	}
	if len(groups) != 2 || len(probes) != 1 || len(groups[0].pcm) != 4*b || &groups[0].pcm[0] != &pcm[0] {
		t.Fatal("expected a single read-only span")
	}
	if !bytes.Equal(groups[1].pcm, append(slices.Clone(pcm[4*b:8*b]), pcm[10*b:18*b]...)) {
		t.Fatal("included blocked speech or exceeded crop")
	}
	for _, p := range [][]byte{groups[0].pcm, groups[1].pcm, probes[0].pcm} {
		if len(p) != cap(p) {
			t.Fatal("spare capacity exposes neighboring samples")
		}
	}
	if !bytes.Equal(before, pcm) {
		t.Fatal("mutated original track")
	}
}

func TestIndependentVoiceBudget(t *testing.T) {
	rows := []Segment{voiceTurn(0, "s1", 0, 15), voiceTurn(1, "s2", 15, 18)}
	const b = asr.BytesPerSecond
	pcm := make([]byte, 24*b)
	for i := range pcm {
		pcm[i] = byte(i % 251)
	}
	calls := 0
	start := time.Now()
	m := &VoiceModel{consent: t.Context(), encode: func(ctx context.Context, audio [][]byte) ([]voiceVector, error) {
		calls++
		deadline, ok := ctx.Deadline()
		if !ok || deadline.Before(start.Add(30*time.Second)) || deadline.After(time.Now().Add(30*time.Second)) {
			t.Fatal("missing independent window time budget", deadline)
		}
		if len(audio) != 2 || !bytes.Equal(audio[0], pcm[:12*b]) || !bytes.Equal(audio[1], pcm[15*b:18*b]) {
			t.Fatal("expected a twelve-second sample and the full three-second reply")
		}
		return []voiceVector{{1}, {1}}, nil
	}}
	labels, err := m.matchIndependent(t.Context(), rows, pcm)
	if err != nil || calls != 1 || labels[0] != "s1" || labels[1] != "s1" {
		t.Fatal(labels, err, calls)
	}
	rows[1].mtdChunk = 0
	if labels, err := m.matchIndependent(t.Context(), rows, pcm); err != nil || len(labels) != 0 || calls != 1 {
		t.Fatal("one window started encoder")
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	rows[1].mtdChunk = 1
	if labels, err := m.matchIndependent(ctx, rows, pcm); !errors.Is(err, context.Canceled) || len(labels) != 0 || calls != 1 {
		t.Fatal("unexpected inference after cancellation")
	}
}

func TestIndependentWindowContinuity(t *testing.T) {
	const second = time.Second
	for _, tc := range []struct {
		name, before, after, want string
		start, wantStart          time.Duration
	}{
		{"mid sentence", "请在下周五之前", "下周五之前提交报告。", "提交报告。", 134 * second, 135 * second},
		{"new reply", "好的", "好的", "好的", 136 * second, 136 * second},
		{"short common prefix", "他说可以", "可以开始了", "可以开始了", 134 * second, 134 * second},
		{"repeated phrase after pause", "下周五之前", "下周五之前提交报告。", "下周五之前提交报告。", 136 * second, 136 * second},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rate := asr.SampleRate
			speech := []vad.Segment{{End: rate * 145}}
			p := DefaultChunkParams()
			p.MaxDur = diarizeChunkMax + independentGrace
			offset := PlanChunks(speech, rate*145, p)[1].mtdWindow(rate).start
			d := &seqDiarizer{results: []asr.Result{
				{Segments: []asr.SpeakerSegment{{Speaker: "S01", Start: 132 * second, End: 135 * second, Text: tc.before}}},
				{Segments: []asr.SpeakerSegment{{Speaker: "S01", Start: tc.start - offset, End: 138*second - offset, Text: tc.after}}},
			}}
			rows, err := diarizeTrack(t.Context(), SourceSystem, d, asr.FileRequest{Lang: "zh"}, rate, make([]byte, 145*asr.BytesPerSecond), speech, true, nil)
			if err != nil || len(rows) != 2 || rows[0].Text != tc.before || rows[1].Text != tc.want || rows[1].Start != tc.wantStart || rows[1].End != 138*second {
				t.Fatalf("boundary: %+v %v", rows, err)
			}
		})
	}
}

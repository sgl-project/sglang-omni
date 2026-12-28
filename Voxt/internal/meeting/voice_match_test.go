package meeting

import (
	"cmp"
	"context"
	"errors"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestVoiceAssignmentIsOneToOne(t *testing.T) {
	// Voice 1 can use either center, voice 2 can use only the first.
	centers := []voiceVector{{1}, {0, 1}}
	local := []voiceVector{{0.8, 0.6 + 0.01}, {1}}
	got := assignVoices(local, centers, nil)
	if !slices.Equal(got, []int{2, 1}) || !slices.Equal(assignVoices(local, centers[:1], nil), []int{0, 1}) {
		t.Fatalf("wrong global assignment: %v", got)
	}
}

func TestVoiceMatchingBoundaries(t *testing.T) {
	rows := []Segment{
		{Source: SourceMic, Speaker: "me", End: 10 * time.Second},
		{Source: SourceSystem, Speaker: "s1", End: time.Second},
		{Source: SourceSystem, Speaker: "s1", Start: time.Second, End: 2 * time.Second},
		{Source: SourceSystem, Speaker: "s2", Start: 2 * time.Second, End: 3 * time.Second},
		{Source: SourceSystem, Speaker: "s2", mtdChunk: 1, Start: 3 * time.Second, End: 18 * time.Second},
		{Source: SourceSystem, mtdChunk: 1, Start: 18 * time.Second, End: 20 * time.Second},
	}
	pcm := make([]byte, 20*asr.BytesPerSecond)
	permission, revoke := context.WithCancel(t.Context())
	defer revoke()
	calls := 0
	model := &VoiceModel{consent: permission, revoke: revoke, encode: func(_ context.Context, groups [][]byte) ([]voiceVector, error) {
		calls++
		if len(groups) != 2 || len(groups[0]) != 2*asr.BytesPerSecond || len(groups[1]) != 12*asr.BytesPerSecond {
			t.Fatal("expected two bounded groups, without mic, short or anonymous rows")
		}
		return []voiceVector{{1}, {1}}, nil
	}}
	got, err := model.match(t.Context(), rows, pcm)
	if err != nil || !maps.Equal(got, map[int]string{1: "s1", 2: "s1", 4: "s1"}) {
		t.Fatalf("labels=%v error=%v", got, err)
	}
	model.Revoke()
	if labels, _ := model.match(t.Context(), rows, pcm); labels != nil || calls != 1 {
		t.Fatal("revoked permission still used the model")
	}
}

func TestVoiceMatchingShortTurn(t *testing.T) {
	rows := []Segment{
		{Source: SourceSystem, Speaker: "s1", End: 10 * time.Second},
		{Source: SourceSystem, Speaker: "s1", mtdChunk: 1, Start: 10 * time.Second, End: 11500 * time.Millisecond},
		{Source: SourceSystem, Speaker: "s1", mtdChunk: 2, Start: 12 * time.Second, End: 22 * time.Second},
	}
	for _, tc := range []struct {
		name string
		last voiceVector
		same bool
	}{
		{"consistent", voiceVector{1}, true},
		{"reused number", voiceVector{0, 1}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			model := VoiceModel{consent: t.Context(), encode: func(_ context.Context, audio [][]byte) ([]voiceVector, error) {
				if len(audio) != 2 {
					t.Fatal("short turn sent to encoder")
				}
				return []voiceVector{{1}, tc.last}, nil
			}}
			got, err := model.match(t.Context(), rows, make([]byte, 22*asr.BytesPerSecond))
			if err != nil || got[0] == "" || got[2] == "" {
				t.Fatalf("labels=%v, err=%v", got, err)
			}
			short := cmp.Or(got[1], rows[1].Speaker)
			if (short == got[0]) != tc.same || (short == got[2]) != tc.same {
				t.Fatalf("short turn %s, labels=%v", short, got)
			}
		})
	}
}

func TestVoiceMatchingShortTurnNeedsBothNeighbors(t *testing.T) {
	// The opening s1 has no preceding evidence. In chunk 2 the matched
	// voice already belongs to s2, so the short s1 must stay separate.
	rows := []Segment{
		{Source: SourceSystem, Speaker: "s1", End: time.Second},
		{Source: SourceSystem, Speaker: "s1", mtdChunk: 1, Start: time.Second, End: 4 * time.Second},
		{Source: SourceSystem, Speaker: "s1", mtdChunk: 2, Start: 4 * time.Second, End: 5 * time.Second},
		{Source: SourceSystem, Speaker: "s2", mtdChunk: 2, Start: 5 * time.Second, End: 8 * time.Second},
		{Source: SourceSystem, Speaker: "s1", mtdChunk: 3, Start: 8 * time.Second, End: 11 * time.Second},
	}
	model := VoiceModel{consent: t.Context(), encode: func(context.Context, [][]byte) ([]voiceVector, error) {
		return []voiceVector{{1}, {1}, {1}}, nil
	}}
	got, err := model.match(t.Context(), rows, make([]byte, 11*asr.BytesPerSecond))
	if err != nil || !maps.Equal(got, map[int]string{1: "s3", 3: "s3", 4: "s3"}) {
		t.Fatalf("unexpected match: %v, err=%v", got, err)
	}
}

func TestVoiceMatchingLiveFinish(t *testing.T) {
	for _, speaker := range []string{"", "s7"} {
		t.Run("live="+speaker, func(t *testing.T) {
			// The microphone heard an echo across the boundary of the recovered reply.
			ctx, cfg, repo, mt, _ := overlapFixture(t, 2, 5, []string{"hello missed by"}, []string{"missed by MOSS"})
			mt.Status = store.MeetingFinishing
			if err := repo.UpdateMeeting(ctx, mt); err != nil {
				t.Fatal(err)
			}
			if err := repo.AppendSegments(ctx, mt.Seq, []store.MeetingSegment{
				{Idx: 0, Source: store.SegmentSystem, Speaker: speaker, Text: "hello", EndMS: 2000, Final: true},
			}); err != nil {
				t.Fatal(err)
			}
			cfg.preserveLiveSpeakers = true
			cfg.Settings = func() settings.Meeting { return settings.Meeting{Speakers: true} }
			requested := false
			cfg.VoiceModel = func() *VoiceModel {
				requested = true
				return &VoiceModel{consent: ctx}
			}
			cfg.Diarizer = func(context.Context) (asr.Diarizer, error) {
				if err := repo.UpdateSegmentTranslation(ctx, mt.Seq, 0, "你好"); err != nil {
					t.Fatal(err)
				}
				return &seqDiarizer{results: []asr.Result{{Segments: []asr.SpeakerSegment{
					{Speaker: "S01", End: 2 * time.Second, Text: "hello"},
					{Speaker: "S07", Start: 3 * time.Second, End: 5 * time.Second, Text: "last reply"},
				}}}}, nil
			}
			if err := FinalizePass(ctx, cfg, mt, nil); err != nil {
				t.Fatal(err)
			}
			saved, rows, err := repo.Meeting(ctx, mt.ID)
			remote := labeledSystemTrack(rows)
			want := 2
			if speaker != "" {
				want++ // The speech detector also heard a reply at 2–3 s.
			}
			if err != nil || saved.Status != store.MeetingDone || len(remote) != want || requested != (speaker == "") {
				t.Fatalf("status=%s voice=%v rows=%v err=%v", saved.Status, requested, rows, err)
			}
			if speaker != "" && (remote[0].Speaker != speaker || remote[0].Translation != "你好") {
				t.Fatalf("lost live label or translation: %+v", remote)
			}
			if speaker != "" && (remote[2].Speaker != "" || remote[2].Text != "missed by MOSS" || remote[2].Start != 2*time.Second || remote[2].End != 3*time.Second) {
				t.Fatalf("missing anonymous reply: %+v", remote)
			}
			if speaker != "" && len(rows) != len(remote) {
				t.Fatalf("echo spanning recovered turn: %+v", rows)
			}
			if tail := remote[1]; tail.Text != "last reply" || tail.Start != 3*time.Second || tail.End != 5*time.Second ||
				tail.Speaker == "" || tail.Speaker == remote[0].Speaker {
				t.Fatalf("missing or misattributed final turn: %+v", tail)
			}
		})
	}
}

func TestLiveFinishRecoversOnlyMissingAudio(t *testing.T) {
	for _, tc := range []string{"plain", "cached pieces", "MOSS spans captions", "empty tail"} {
		t.Run(tc, func(t *testing.T) {
			ctx, cfg, repo, mt, _ := overlapFixture(t, 2, 8, []string{"local"}, nil)
			mt.Status = store.MeetingFinishing
			if err := repo.UpdateMeeting(ctx, mt); err != nil {
				t.Fatal(err)
			}
			original := []store.MeetingSegment{
				{MeetingSeq: mt.Seq, Source: store.SegmentSystem, Speaker: "s7", Text: "remote", Translation: "远端", EndMS: 2000, Final: true},
				{MeetingSeq: mt.Seq, Idx: 1, Source: store.SegmentSystem, Text: "reply", StartMS: 3000, EndMS: 5000, Final: true},
			}
			if err := repo.AppendSegments(ctx, mt.Seq, original); err != nil {
				t.Fatal(err)
			}
			cfg.preserveLiveSpeakers = true
			file := &overlapFileASR{texts: []string{"yes", "late sentence"}}
			if tc == "empty tail" {
				file.texts[1] = ""
			}
			asrFor := cfg.ASR
			cfg.ASR = func(ctx context.Context, src Source) (TrackASR, error) {
				if src == SourceSystem {
					return TrackASR{Caps: file.Caps(), File: file}, nil
				}
				return asrFor(ctx, src)
			}
			if tc == "cached pieces" {
				cfg.livePieces = &livePieces{meeting: mt.ID, tracks: map[Source]*pieceTrack{
					SourceSystem: {done: samplesAt(5 * time.Second), segs: []Segment{{End: 5 * time.Second, Text: "whole piece"}}},
				}}
			}
			if tc == "MOSS spans captions" {
				cfg.Settings = func() settings.Meeting { return settings.Meeting{Speakers: true} }
				cfg.Diarizer = func(context.Context) (asr.Diarizer, error) {
					return &seqDiarizer{results: []asr.Result{{Text: "remote yes reply late sentence"}}}, nil
				}
			}
			passErr := FinalizePass(ctx, cfg, mt, nil)
			saved, rows, err := repo.Meeting(ctx, mt.ID)
			if err != nil || len(rows) < 2 || !slices.Equal(rows[:2], original) {
				t.Fatalf("changed live rows: %+v, %v", rows, err)
			}
			if tc == "empty tail" {
				if !errors.Is(passErr, ErrFinalizeRetry) || len(rows) != 2 || saved.Status != store.MeetingInterrupted || saved.Audio == "" {
					t.Fatalf("incomplete pass: %+v, rows=%+v err=%v", saved, rows, passErr)
				}
				if _, err := os.Stat(filepath.Join(cfg.Dir, mt.Audio, "system.wav")); err != nil {
					t.Fatal(err)
				}
				return
			}
			remote := labeledSystemTrack(rows)
			if passErr != nil || saved.Status != store.MeetingDone || saved.Audio != "" || file.n != 2 || len(remote) != 4 ||
				remote[2].Text != "yes" || remote[2].Start != 2*time.Second || remote[2].End != 3*time.Second ||
				remote[3].Text != "late sentence" || remote[3].Start != 5*time.Second || remote[3].End != 8*time.Second || remote[3].Speaker != "" {
				t.Fatalf("calls=%d rows=%+v err=%v", file.n, rows, passErr)
			}
		})
	}
}

func TestLiveGapIgnoresSpeechPadding(t *testing.T) {
	// The initial scan reaches into the pause. The gap itself is silent.
	ts := trackSpeech{
		kept:  []Segment{{Start: 2 * time.Second, End: 3 * time.Second}, {End: time.Second}, {End: 900 * time.Millisecond}},
		model: &trackVAD{},
	}
	pcm := make([]byte, 3*asr.BytesPerSecond)
	ts.speech, _ = wholeSpeech{}.Speech(t.Context(), pcm, asr.SampleRate)
	file := &overlapFileASR{}
	got, err := ts.recoverLiveGaps(t.Context(), nil, TrackASR{File: file}, pcm, DefaultChunkParams(), nil)
	if err != nil || len(got) != 0 || file.n != 0 {
		t.Fatalf("transcribed silence: rows=%+v calls=%d err=%v", got, file.n, err)
	}
}

func TestUncoveredTurns(t *testing.T) {
	live := []Segment{{End: time.Second}, {Start: 2 * time.Second, End: 3 * time.Second}}
	gap := Segment{Start: time.Second, End: 2*time.Second + time.Microsecond, Text: "reply"}
	got := uncoveredTurns(live, []Segment{
		{End: 2 * time.Second, Text: "overlaps first caption"},
		gap,
		{Start: time.Second, End: 3 * time.Second, Text: "overlaps last caption"},
		{Start: 4 * time.Second, End: 4*time.Second + time.Microsecond, Text: "empty in SQLite"},
	})
	if len(got) != 1 || got[0] != gap {
		t.Fatalf("expected just the missing reply: %+v", got)
	}
}

func TestLiveFinishRejectsStaleTranscript(t *testing.T) {
	ctx, cfg, repo, mt, _ := overlapFixture(t, 2, 5, []string{"replacement"}, nil)
	mt.Status = store.MeetingFinishing
	if err := repo.UpdateMeeting(ctx, mt); err != nil {
		t.Fatal(err)
	}
	if err := repo.AppendSegments(ctx, mt.Seq, []store.MeetingSegment{
		{Source: store.SegmentMic, Text: "original", EndMS: 1000, Final: true},
		{Idx: 1, Source: store.SegmentSystem, Speaker: "s7", Text: "hello", EndMS: 2000, Final: true},
	}); err != nil {
		t.Fatal(err)
	}
	cfg.preserveLiveSpeakers = true
	cfg.Settings = func() settings.Meeting { return settings.Meeting{Speakers: true} }
	cfg.Diarizer = func(context.Context) (asr.Diarizer, error) {
		if err := repo.UpdateSegmentTexts(ctx, mt.Seq, map[int]string{1: "edited"}); err != nil {
			t.Fatal(err)
		}
		return &seqDiarizer{results: []asr.Result{{Segments: []asr.SpeakerSegment{
			{Speaker: "S02", Start: 3 * time.Second, End: 5 * time.Second, Text: "last reply"},
		}}}}, nil
	}
	if err := FinalizePass(ctx, cfg, mt, nil); !errors.Is(err, ErrFinalizeRetry) {
		t.Fatalf("expected retry, got %v", err)
	}
	saved, rows, err := repo.Meeting(ctx, mt.ID)
	if err != nil || saved.Status != store.MeetingInterrupted || saved.Audio != mt.Audio ||
		len(rows) != 2 || rows[0].Text != "original" || rows[1].Text != "edited" {
		t.Fatalf("stale pass: status=%s audio=%q rows=%+v err=%v", saved.Status, saved.Audio, rows, err)
	}
	if _, err := os.Stat(filepath.Join(cfg.Dir, mt.Audio, "system.wav")); err != nil {
		t.Fatal(err)
	}
}

func TestVoiceMatchingRevokedBeforeSave(t *testing.T) {
	ctx, cfg, repo, mt, _ := overlapFixture(t, 2, 5, nil, nil)
	permission, revoke := context.WithCancel(ctx)
	proposal := voicePass{model: &VoiceModel{consent: permission}, labels: map[int]string{0: "s9"}}
	revoke()
	done := map[Source][]Segment{SourceSystem: {{Speaker: "s1", Text: "hello", End: time.Second}}}
	if err := proposal.save(ctx, cfg, mt, nil, done); err != nil {
		t.Fatal(err)
	}
	_, rows, err := repo.Meeting(ctx, mt.ID)
	if err != nil || len(rows) != 1 || rows[0].Speaker != "s1" {
		t.Fatalf("revoked proposal applied: %v, err=%v", rows, err)
	}
}

func TestVoiceMatchingReprocess(t *testing.T) {
	for _, mode := range []string{"off", "on", "failed", "invalid", "partial", "revoked", "rename", "edit", "expire"} {
		t.Run(mode, func(t *testing.T) {
			ctx, cfg, repo, mt, _ := overlapFixture(t, 2, 130, []string{"local", "local"}, nil)
			cfg.Privacy = func() settings.Privacy { return settings.Privacy{KeepHistory: true, KeepAudio: true} }
			cfg.Settings = func() settings.Meeting { return settings.Meeting{Speakers: true} }
			first := asr.Result{Segments: []asr.SpeakerSegment{
				{Speaker: "S01", End: 2 * time.Second, Text: "first turn"},
				{Speaker: "S02", Start: 3 * time.Second, End: 5 * time.Second, Text: "second turn"},
			}}
			second := asr.Result{Segments: []asr.SpeakerSegment{
				{Speaker: "S01", Start: 3 * time.Second, End: 5 * time.Second, Text: "another question"},
				{Speaker: "S02", Start: 6 * time.Second, End: 8 * time.Second, Text: "last reply"},
			}}
			d := &seqDiarizer{results: []asr.Result{first, second, first, second, first, second}}
			cfg.Diarizer = func(context.Context) (asr.Diarizer, error) { return d, nil }
			permission, revoke := context.WithCancel(ctx)
			defer revoke()
			names := map[string]string{"s1": "Ann", "s2": "Bob"}
			change := mode == "rename" || mode == "edit" || mode == "expire"
			if change {
				// Establish the numbered transcript the user is editing.
				if err := NewManager(cfg).Reprocess(ctx, mt.ID); err != nil {
					t.Fatal(err)
				}
			}
			_, before, err := repo.Meeting(ctx, mt.ID)
			if err != nil {
				t.Fatal(err)
			}
			calls := 0
			voice := &VoiceModel{consent: permission, revoke: revoke, encode: func(ctx context.Context, _ [][]byte) ([]voiceVector, error) {
				calls++
				switch mode {
				case "failed":
					return nil, errors.New("unavailable")
				case "invalid":
					return []voiceVector{{1}, {0, 1}, {float32(math.NaN())}, {1}}, nil
				case "partial":
					return []voiceVector{{1}}, nil
				case "revoked":
					revoke()
					<-ctx.Done()
				case "rename":
					if err := repo.RenameSpeakers(ctx, mt.ID, names); err != nil {
						t.Fatal(err)
					}
				case "edit":
					row := &before[len(before)-1]
					row.Text, row.Translation = "edited", "translated"
					if err := repo.UpdateSegmentTexts(ctx, mt.Seq, map[int]string{row.Idx: row.Text}); err != nil {
						t.Fatal(err)
					}
					if err := repo.UpdateSegmentTranslation(ctx, mt.Seq, row.Idx, row.Translation); err != nil {
						t.Fatal(err)
					}
				case "expire":
					current, _, err := repo.Meeting(ctx, mt.ID)
					if err != nil {
						t.Fatal(err)
					}
					current.Audio = ""
					if err := repo.UpdateMeeting(ctx, current); err != nil {
						t.Fatal(err)
					}
				}
				return []voiceVector{{1}, {0, 1}, {0, 1}, {1}}, nil
			}}
			cfg.VoiceModel = func() *VoiceModel {
				if mode == "off" {
					return nil
				}
				return voice
			}
			m := NewManager(cfg)
			if change {
				if err := m.Reprocess(ctx, mt.ID); !errors.Is(err, ErrFinalizeRetry) {
					t.Fatalf("expected a stale pass, got %v", err)
				}
				saved, rows, err := repo.Meeting(ctx, mt.ID)
				if err != nil || calls != 1 || !slices.Equal(rows, before) {
					t.Fatalf("stale pass replaced transcript: %v, calls=%d", err, calls)
				}
				if mode == "rename" && !maps.Equal(speakerNames(saved.Speakers), names) {
					t.Fatal("lost concurrent rename")
				}
				if mode == "expire" && saved.Audio != "" {
					t.Fatal("restored expired recording")
				}
				return
			}
			want := []string{"s1", "s2", "s1", "s2"}
			if mode == "on" {
				want = []string{"s1", "s2", "s2", "s1"}
			}
			for pass := 0; pass < 3; pass++ {
				if pass == 1 {
					if err := m.RenameSpeakers(ctx, mt.ID, names); err != nil {
						t.Fatal(err)
					}
				}
				if err := m.Reprocess(ctx, mt.ID); err != nil {
					t.Fatal(err)
				}
				if pass == 0 && (len(d.requests) != 2 || !strings.Contains(d.requests[1].Prompt, "earlier part") || !strings.Contains(d.requests[1].Prompt, "second turn")) {
					t.Fatal("voice matching must preserve the original MOSS transcript context")
				}
				saved, rows, err := repo.Meeting(ctx, mt.ID)
				remote := labeledSystemTrack(rows)
				if err != nil || len(remote) != 4 || pass > 0 && !maps.Equal(speakerNames(saved.Speakers), names) {
					t.Fatalf("pass %d: rows=%v names=%s error=%v", pass, remote, saved.Speakers, err)
				}
				for i, line := range remote {
					start := []int64{0, 3000, 121880, 124880}[i]
					if line.Speaker != want[i] || line.Text != d.results[i/2].Segments[i%2].Text || line.Start.Milliseconds() != start || line.End.Milliseconds() != start+2000 {
						t.Errorf("pass %d: row %d = %+v, want %s at %d", pass, i, line, want[i], start)
					}
				}
			}
			if mode == "off" && calls != 0 || mode != "off" && calls != 1 {
				t.Fatalf("encoder calls: %d", calls)
			}
			if mode != "on" {
				return
			}
			for _, step := range []struct {
				clear, remaining string
				wantCalls        int
			}{{"s1", "Bob", 1}, {"s2", "", 2}} {
				if err := m.RenameSpeakers(ctx, mt.ID, map[string]string{step.clear: ""}); err != nil {
					t.Fatal(err)
				}
				d.results = append(d.results, first, second)
				if err := m.Reprocess(ctx, mt.ID); err != nil {
					t.Fatal(err)
				}
				saved, _, err := repo.Meeting(ctx, mt.ID)
				got := speakerNames(saved.Speakers)
				if err != nil || got["s1"] != "" || got["s2"] != step.remaining || calls != step.wantCalls {
					t.Fatalf("cleared %s: names=%s calls=%d err=%v", step.clear, saved.Speakers, calls, err)
				}
			}
		})
	}
}

func TestVoiceMatchingTrackFailure(t *testing.T) {
	for _, tc := range []string{"plain", "voice matching", "expired"} {
		ctx, cfg, repo, mt, _ := overlapFixture(t, 2, 5, []string{"replacement"}, nil)
		speaker := ""
		if tc != "plain" {
			speaker = "s1"
			cfg.Settings = func() settings.Meeting { return settings.Meeting{Speakers: true} }
			cfg.VoiceModel = func() *VoiceModel { return &VoiceModel{consent: ctx} }
		}
		if err := repo.AppendSegments(ctx, mt.Seq, []store.MeetingSegment{
			{Idx: 0, Source: store.SegmentMic, Text: "original", Translation: "saved"},
			{Idx: 1, Source: store.SegmentSystem, Speaker: speaker, Text: "remote", Translation: "translated"},
		}); err != nil {
			t.Fatal(err)
		}
		_, before, err := repo.Meeting(ctx, mt.ID)
		if err != nil {
			t.Fatal(err)
		}
		failed := errors.New("system track failed after mic transcription")
		if tc == "plain" {
			asrFor := cfg.ASR
			cfg.ASR = func(ctx context.Context, src Source) (TrackASR, error) {
				if src == SourceSystem {
					return TrackASR{}, failed
				}
				return asrFor(ctx, src)
			}
		}
		cfg.Diarizer = func(context.Context) (asr.Diarizer, error) {
			if tc == "expired" {
				current, _, err := repo.Meeting(ctx, mt.ID)
				if err != nil {
					t.Fatal(err)
				}
				current.Audio = ""
				if err := repo.UpdateMeeting(ctx, current); err != nil {
					t.Fatal(err)
				}
			}
			return nil, failed
		}
		if err := NewManager(cfg).Reprocess(ctx, mt.ID); !errors.Is(err, failed) {
			t.Fatalf("lost recognition error: %v", err)
		}
		saved, rows, err := repo.Meeting(ctx, mt.ID)
		if err != nil || !slices.Equal(rows, before) {
			t.Fatalf("partial save after track failure: %+v, err=%v", rows, err)
		}
		if tc == "expired" {
			if saved.Audio != "" || !saved.AudioUntil.IsZero() || saved.Status != store.MeetingDone {
				t.Fatalf("restored expired recording: %+v", saved)
			}
		} else if saved.Audio != mt.Audio || saved.AudioUntil.IsZero() || saved.Status != store.MeetingInterrupted {
			t.Fatalf("missing retry recording: %+v", saved)
		}
	}
}

func TestVoiceModelRejectsWrongWeights(t *testing.T) {
	path := filepath.Join(t.TempDir(), "wrong.onnx")
	if err := os.WriteFile(path, []byte("wrong"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(path, 28281164); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenVoiceModel(os.Args[0], path, false); err == nil {
		t.Fatal("accepted unverified model")
	}
}

type cancelVoiceSave struct {
	store.Meetings
	revoke context.CancelFunc
	calls  int
}

func (s *cancelVoiceSave) SaveMatchedTracks(ctx context.Context, mt store.Meeting, previous []store.MeetingSegment, tracks map[store.SegmentSource]store.MatchedTrack) (bool, error) {
	s.calls++
	if s.calls == 1 {
		s.revoke()
		return false, context.Canceled
	}
	return s.Meetings.SaveMatchedTracks(ctx, mt, previous, tracks)
}

func TestIndependentVoiceSave(t *testing.T) {
	for _, mode := range []string{"matched", "revoked during save", "no evidence", "all anchored on error"} {
		t.Run(mode, func(t *testing.T) {
			ctx, cfg, repo, mt, _ := overlapFixture(t, 2, 12, nil, nil)
			permission, revoke := context.WithCancel(ctx)
			defer revoke()
			model := &VoiceModel{consent: permission}
			cfg.VoiceModel = func() *VoiceModel { return model }
			proposed := voicePass{independent: true, model: model, labels: map[int]string{0: "s1", 1: "s1", 2: "s161", 3: "s161"}}
			rows := []Segment{voiceTurn(0, "s1", 0, 3), voiceTurn(1, "s1", 3, 6), voiceTurn(40, "s161", 6, 9), voiceTurn(41, "s165", 9, 12)}
			if mode == "all anchored on error" {
				rows[2].Speaker, rows[3].Speaker = "s1", "s1"
				proposed.matchFailed, proposed.labels = true, nil
			}
			var warnings []string
			cfg.Warn = func(s string) { warnings = append(warnings, s) }
			before := slices.Clone(rows)
			interrupted := &cancelVoiceSave{Meetings: repo, revoke: revoke}
			if mode == "revoked during save" {
				cfg.Store = interrupted
			}
			if mode == "no evidence" {
				proposed.labels = nil
			}
			if err := proposed.save(ctx, cfg, mt, nil, map[Source][]Segment{SourceSystem: rows}); err != nil {
				t.Fatal(err)
			}
			if mode == "revoked during save" && interrupted.calls != 2 {
				t.Fatal("expected one transcript-only retry")
			}
			_, saved, err := repo.Meeting(ctx, mt.ID)
			if err != nil || len(saved) != 4 || !slices.Equal(rows, before) {
				t.Fatal(err, saved)
			}
			want := []string{"s1", "s1", "", ""}
			if mode == "matched" {
				want[2], want[3] = "s2", "s2"
				if len(warnings) != 0 {
					t.Fatal(warnings)
				}
			} else if len(warnings) != 1 {
				t.Fatalf("expected a single warning, got %q", warnings)
			} else if mode == "all anchored on error" {
				want[2], want[3] = "s1", "s1"
				if strings.Contains(warnings[0], "blank") {
					t.Fatal(warnings)
				}
			}
			for i, row := range saved {
				if row.Speaker != want[i] || row.Text != rows[i].Text {
					t.Fatal(i, row)
				}
			}
		})
	}
}

func TestVoiceAssignmentThreshold(t *testing.T) {
	for _, score := range []float64{.5999, .6001} {
		v := voiceVector{float32(score), float32(math.Sqrt(1 - score*score))}
		if got := assignVoices([]voiceVector{v}, []voiceVector{{1}}, nil); (got[0] == 1) != (score > .60) {
			t.Fatal(score, got)
		}
	}
}

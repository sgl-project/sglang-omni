package meeting_test

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

// A shared microphone carries all in-person speakers when the system track is silent.
func TestFinalizeLabelsSharedMicrophoneWhenSystemAudioIsSilent(t *testing.T) {
	first := asr.SpeakerSegment{End: time.Second, Speaker: "S01", Text: "first person"}
	second := asr.SpeakerSegment{Start: time.Second, End: 2 * time.Second, Speaker: "S02", Text: "second person"}
	for _, test := range []struct {
		name     string
		result   asr.Result
		speakers []string
		texts    []string
	}{
		{
			name:     "two people sharing one microphone",
			result:   asr.Result{Segments: []asr.SpeakerSegment{first, second}},
			speakers: []string{"s1", "s2"},
			texts:    []string{"first person", "second person"},
		},
		{
			name:     "one person keeps Me",
			result:   asr.Result{Segments: []asr.SpeakerSegment{first}},
			speakers: []string{"me"},
			texts:    []string{"ordinary microphone transcript"},
		},
		{
			name:     "unlabeled result keeps Me",
			result:   asr.Result{Text: "unlabeled model response"},
			speakers: []string{"me"},
			texts:    []string{"ordinary microphone transcript"},
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			ctx := context.Background()
			root := t.TempDir()
			db, err := sqlitestore.Open(ctx, filepath.Join(root, "db"))
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { db.Close() })
			const meetingID = "shared-microphone"
			meetDir := filepath.Join(root, "meetings", meetingID)
			if err := os.MkdirAll(meetDir, 0o755); err != nil {
				t.Fatal(err)
			}
			micPCM := tonePCM(rateSamples(2 * time.Second))
			writeWAV(t, meetDir, "mic.wav", micPCM)
			writeWAV(t, meetDir, "system.wav", asr.Silence(2*time.Second))
			mt, err := db.Meetings().CreateMeeting(ctx, store.Meeting{
				ID: meetingID, CreatedAt: time.Now(), Status: store.MeetingDone,
				Mode: store.MeetingModeMeeting, Audio: meetingID, DurationMS: 2000,
			})
			if err != nil {
				t.Fatal(err)
			}
			micASR := &seqFileASR{texts: []string{"ordinary microphone transcript"}}
			systemASR := &seqFileASR{}
			diarizer := &fakeDiarizer{result: test.result}
			cfg := meeting.Config{
				Store:    db.Meetings(),
				Dir:      filepath.Join(root, "meetings"),
				Settings: func() settings.Meeting { return settings.Meeting{Speakers: true} },
				Privacy:  func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
				ASR: func(_ context.Context, src meeting.Source) (meeting.TrackASR, error) {
					if src == meeting.SourceMic {
						return meeting.TrackASR{Caps: micASR.Caps(), File: micASR}, nil
					}
					return meeting.TrackASR{Caps: systemASR.Caps(), File: systemASR}, nil
				},
				Diarizer:      func(context.Context) (asr.Diarizer, error) { return diarizer, nil },
				DiarizerReady: func() bool { return true },
			}
			if err := meeting.FinalizePass(ctx, cfg, mt, nil); err != nil {
				t.Fatal(err)
			}
			if len(diarizer.requests) != 1 {
				t.Fatalf("got %d diarization requests, want one", len(diarizer.requests))
			}
			if !slices.Equal(diarizer.requests[0].Audio, micPCM) {
				t.Fatalf("diarization did not receive the entire microphone track, got %d PCM bytes, want %d", len(diarizer.requests[0].Audio), len(micPCM))
			}
			_, stored, err := db.Meetings().Meeting(ctx, meetingID)
			if err != nil {
				t.Fatal(err)
			}
			if len(stored) != len(test.speakers) {
				t.Fatalf("stored segments %+v, want %d", stored, len(test.speakers))
			}
			for i, segment := range stored {
				if segment.Source != store.SegmentMic || segment.Speaker != test.speakers[i] || segment.Text != test.texts[i] {
					t.Errorf("segment %d = %+v, want microphone speaker %q and text %q", i, segment, test.speakers[i], test.texts[i])
				}
			}
		})
	}
}

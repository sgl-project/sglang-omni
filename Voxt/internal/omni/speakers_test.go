package omni

import (
	"slices"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni/omnitest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/speaker"
)

// TestSpeakersStream: Sortformer runs as sortformer_server; Open makes the
// compiling warm-up on a socket of its own, past the speaker cache's first
// compression; the meeting's 200 ms packets
// go as whole feeds of FeedFrames frames, whose frames lie end to end on the
// audio's clock and carry the four speakers' probabilities.
func TestSpeakersStream(t *testing.T) {
	f := newFake(t, omnitest.Opts{}, withServers(t, "sortformer_server"))
	m, err := NewSpeakers(f.rt, f.model(SpeakerSortformer))
	if err != nil {
		t.Fatal(err)
	}
	stream, err := m.Open(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	feed := speakerFeedFrames*sortformerFrameSamples - 1
	// Exactly two feeds: a byte lost between packets loses the second.
	pcm := append(tone(time.Duration(feed)*time.Second/sampleRate, 0.3), make([]byte, 2*feed)...)
	var frames []speaker.Frame
	for len(pcm) > 0 {
		n := min(len(pcm), asr.BytesPerSecond/5+1) // odd: a sample split across packets
		got, err := stream.Push(t.Context(), pcm[:n])
		if err != nil {
			t.Fatal(err)
		}
		frames = append(frames, got...)
		pcm = pcm[n:]
	}
	if err := stream.Close(); err != nil {
		t.Fatal(err)
	}
	if len(frames) != 2*speakerFeedFrames {
		t.Fatalf("%d frames, want two feeds of %d", len(frames), speakerFeedFrames)
	}
	var at time.Duration
	for i, fr := range frames {
		if fr.Start != at || fr.End <= fr.Start {
			t.Fatalf("frame %d is %v-%v after %v", i, fr.Start, fr.End, at)
		}
		at = fr.End
		speech := i < speakerFeedFrames
		if (fr.Scores[0] > 0.9) != speech || fr.Scores[4] != 0 {
			t.Fatalf("frame %d (speech %v): %v", i, speech, fr.Scores)
		}
	}
	if want := time.Duration(2*feed) * time.Second / sampleRate; at != want {
		t.Fatalf("frames end at %v, the audio at %v", at, want)
	}
	f.rt.Close()
	launches := f.records("launch")
	if len(launches) != 1 || launches[0].Binary != "sortformer_server" || !slices.Contains(launches[0].Args, "sortformer") {
		t.Fatalf("launches %+v", launches)
	}
	streams := f.waitRecords("diarization-stream", 2)
	if len(streams) != 2 || streams[0].Samples != speakerWarmFeeds*feed || streams[1].Samples != 2*feed {
		t.Fatalf("streams %+v, want the warm-up's %d feeds and two of %d samples", streams, speakerWarmFeeds, feed)
	}
}

// TestSpeakersWarm: Warm starts the server and makes the warm-up alone.
func TestSpeakersWarm(t *testing.T) {
	f := newFake(t, omnitest.Opts{}, withServers(t, "sortformer_server"))
	m, err := NewSpeakers(f.rt, f.model(SpeakerSortformer))
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Warm(t.Context()); err != nil {
		t.Fatal(err)
	}
	f.rt.Close()
	feed := speakerFeedFrames*sortformerFrameSamples - 1
	if s := f.records("diarization-stream"); len(s) != 1 || s[0].Samples != speakerWarmFeeds*feed {
		t.Fatalf("streams %+v", s)
	}
	if speakerWarmFeeds*speakerFeedFrames <= 188+188 {
		t.Fatal("the warm-up does not reach the speaker cache's first compression")
	}
}

// TestSpeakersOnBaseServer: a runtime without sortformer_server (built
// before it) runs Sortformer on qwen3_asr_server, which serves the kind.
func TestSpeakersOnBaseServer(t *testing.T) {
	f := newFake(t, omnitest.Opts{}, withServers(t))
	m, err := NewSpeakers(f.rt, f.model(SpeakerSortformer))
	if err != nil {
		t.Fatal(err)
	}
	stream, err := m.Open(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	_ = stream.Close()
	if l := f.records("launch"); len(l) != 1 || l[0].Binary != "qwen3_asr_server" {
		t.Fatalf("launches %+v", l)
	}
}

// TestLayFrames: a feed's frames cover its samples exactly, whatever the
// server's rounding: 4.96 s answered with 63 frames still ends at 4.96 s.
func TestLayFrames(t *testing.T) {
	frames := layFrames(16000, 79360, make([][sortformerSlots]float32, 63))
	if frames[0].Start != time.Second || frames[62].End != time.Second+4960*time.Millisecond {
		t.Fatalf("%v-%v", frames[0].Start, frames[62].End)
	}
	for i := 1; i < len(frames); i++ {
		if frames[i].Start != frames[i-1].End {
			t.Fatalf("gap before frame %d", i)
		}
	}
}

func TestSpeakerSortformerRuns(t *testing.T) {
	if !Runs(SpeakerSortformer) {
		t.Fatal("Sortformer is not served here")
	}
}

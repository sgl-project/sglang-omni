package meeting

import (
	"context"
	"path/filepath"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/speaker"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

// frames of 80 ms: sure frames for slot, or unsure ones (no voice above 0.7).
func feed(v *acousticSpeakers, at *time.Duration, slot int, d time.Duration, sure bool) {
	for end := *at + d; *at < end; *at += 80 * time.Millisecond {
		scores := [8]float32{}
		if sure {
			scores[slot] = 0.95
		} else {
			scores[slot], scores[(slot+1)%8] = 0.6, 0.3
		}
		v.add([]speaker.Frame{{Start: *at, End: *at + 80*time.Millisecond, Scores: scores}})
	}
}

// At a meeting's start the model is unsure of much of a voice's first line;
// what it is sure of decides, so that line gets the voice's number.
func TestUnsureFramesDoNotHideAVoice(t *testing.T) {
	var v acousticSpeakers
	at := time.Duration(0)
	feed(&v, &at, 2, 2*time.Second, false) // the first line: 40% unsure,
	feed(&v, &at, 2, 3*time.Second, true)  // then 60% sure
	line := [2]time.Duration{0, at}
	feed(&v, &at, 2, time.Second, true)
	if v.slots[2] != "s1" {
		t.Fatalf("numbers %v", v.slots)
	}
	if id := v.forRange(line[0], line[1]); id != "s1" {
		t.Fatalf("first line: %q", id)
	}
	// Two voices sure in one line (a line across two people): no number.
	start := at
	feed(&v, &at, 2, 2*time.Second, true)
	feed(&v, &at, 5, 2*time.Second, true)
	if id, _ := v.labelFor(start, at); id != "" {
		t.Fatalf("a line across two voices: %q", id)
	}
}

// A voice without its number shows a tentative one at once, keeps it as its
// number when it gets there, and a short reply goes back to Others.
func TestTentativeNumbers(t *testing.T) {
	var v acousticSpeakers
	at := time.Duration(0)
	feed(&v, &at, 1, time.Second, true) // "I can hear you"
	reply := [2]time.Duration{0, at}
	if id, tentative := v.labelFor(reply[0], reply[1]); id != "~1" || !tentative {
		t.Fatalf("reply: %q %v", id, tentative)
	}
	start := at
	feed(&v, &at, 4, 2*time.Second, true)
	if id, tentative := v.labelFor(start, at); id != "~2" || !tentative {
		t.Fatalf("speaker before its number: %q %v", id, tentative)
	}
	feed(&v, &at, 4, 2*time.Second, true) // 4 s: numbered
	if id, tentative := v.labelFor(start, start+2*time.Second); id != "s1" || tentative {
		t.Fatalf("its first line once numbered: %q %v", id, tentative)
	}
	if id, _ := v.labelFor(reply[0], reply[1]); id != "~2" {
		t.Fatalf("the reply waits after the numbered voice: %q", id)
	}
	feed(&v, &at, 4, speakerTentative, true)
	if id, tentative := v.labelFor(reply[0], reply[1]); id != "" || tentative {
		t.Fatalf("a short reply long gone: %q %v", id, tentative)
	}
}

type recordingStore struct {
	store.Meetings
	written []map[int]string
}

func (r *recordingStore) UpdateSegmentSpeakers(ctx context.Context, seq int64, labels map[int]string) error {
	r.written = append(r.written, labels)
	return nil
}

// A tentative number is shown, never stored; the real one is stored.
func TestTentativeNumbersAreNotStored(t *testing.T) {
	ctx := context.Background()
	db, err := sqlitestore.Open(ctx, filepath.Join(t.TempDir(), "db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	rec := &recordingStore{Meetings: db.Meetings()}
	m := NewManager(Config{Store: rec})
	m.id, m.seq, m.state = "t", 1, StateRecording
	m.voice = &voiceRun{}
	m.snap = Snapshot{ID: "t", State: StateRecording, Segments: []Segment{{ID: "a", StoreIdx: 7, Source: SourceSystem, Start: 0, End: 2 * time.Second, Text: "Hello."}}}
	sure := func(from, to time.Duration) []speaker.Frame {
		var out []speaker.Frame
		for at := from; at < to; at += 80 * time.Millisecond {
			out = append(out, speaker.Frame{Start: at, End: at + 80*time.Millisecond, Scores: [8]float32{0, 0, 0.95}})
		}
		return out
	}
	m.observeVoiceFrames("t", sure(0, 2*time.Second))
	if got := m.Current().Segments[0].Speaker; got != "~1" || len(rec.written) != 0 {
		t.Fatalf("tentative: %q, stored %v", got, rec.written)
	}
	m.observeVoiceFrames("t", sure(2*time.Second, 4*time.Second))
	if got := m.Current().Segments[0].Speaker; got != "s1" || len(rec.written) != 1 || rec.written[0][7] != "s1" {
		t.Fatalf("numbered: %q, stored %v", got, rec.written)
	}
}

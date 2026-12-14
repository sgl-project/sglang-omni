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
	if id, _ := v.labelFor(line[0], line[1]); id != "s1" {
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

func TestLiveSpeakerWindowFollowsSystemAudio(t *testing.T) {
	m := NewManager(Config{})
	tr := &trackTranscriber{mgr: m, src: SourceSystem, timeBase: 5 * time.Second, live: &Live{timeline: 2 * time.Second}}
	tr.live.committer.BeginPhrase(time.Second)
	tr.updateLive("reply")
	before := m.Current()
	tr.live.timeline += time.Second
	tr.updateLive("reply")
	mic := &trackTranscriber{mgr: m, src: SourceMic, live: &Live{}}
	mic.updateLive("local")
	after := m.Current()
	if before.LiveSystemStart != 6*time.Second || before.LiveSystemEnd != 7*time.Second ||
		after.LiveSystemStart != before.LiveSystemStart || after.LiveSystemEnd != 8*time.Second {
		t.Fatalf("system window %v–%v then %v–%v", before.LiveSystemStart, before.LiveSystemEnd, after.LiveSystemStart, after.LiveSystemEnd)
	}
}

func TestSpeakerConfirmedAtThreeSeconds(t *testing.T) {
	var v acousticSpeakers
	const step = 10 * time.Millisecond
	for i := range 300 {
		v.add([]speaker.Frame{{Start: v.until, End: v.until + step, Scores: [8]float32{.95}}})
		if i == 298 && v.liveLabel() != "~1" {
			t.Fatal("expected a preview after 2990 ms")
		}
	}
	if v.liveLabel() != "s1" {
		t.Fatal("expected the same number to be confirmed at 3000 ms")
	}
}

// A completed line can reuse a preview until it expires or is confirmed.
func TestTentativeNumbers(t *testing.T) {
	var v acousticSpeakers
	at := time.Duration(0)
	feed(&v, &at, 1, time.Second, true) // "I can hear you"
	reply := [2]time.Duration{0, at}
	if id := v.liveLabel(); id != "~1" {
		t.Fatalf("first preview: %q", id)
	}
	if id, tentative := v.labelFor(reply[0], reply[1]); id != "~1" || !tentative {
		t.Fatalf("reply: %q %v", id, tentative)
	}
	start := at
	feed(&v, &at, 4, 2*time.Second, true)
	if id := v.liveLabel(); id != "~2" {
		t.Fatalf("second preview: %q", id)
	}
	if id, tentative := v.labelFor(start, at); id != "~2" || !tentative {
		t.Fatalf("speaker before its number: %q %v", id, tentative)
	}
	feed(&v, &at, 4, 2*time.Second, true) // 4 s: numbered
	if id, tentative := v.labelFor(start, start+2*time.Second); id != "s2" || tentative {
		t.Fatalf("its first line once numbered: %q %v", id, tentative)
	}
	if id, _ := v.labelFor(reply[0], reply[1]); id != "~1" {
		t.Fatalf("the reply changed numbers: %q", id)
	}
	feed(&v, &at, 4, speakerTentative, true)
	if id, tentative := v.labelFor(reply[0], reply[1]); id != "" || tentative {
		t.Fatalf("a short reply long gone: %q %v", id, tentative)
	}
	feed(&v, &at, 5, speakerHold, true)
	feed(&v, &at, 1, speakerHold, true)
	if v.slots[5] != "s3" || v.slots[1] != "s1" {
		t.Fatalf("expired preview was reassigned: %v", v.slots)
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

func TestLivePreviewNeedsOneContinuousVoice(t *testing.T) {
	m := &Manager{id: "t", state: StateRecording, voice: &voiceRun{}, snap: Snapshot{State: StateRecording}}
	at := time.Duration(0)
	push := func(d time.Duration, scores [8]float32, want string) {
		t.Helper()
		m.observeVoiceFrames("t", []speaker.Frame{{Start: at, End: at + d, Scores: scores}})
		at += d
		if s := m.Current(); s.LiveSpeakers[SourceSystem] != want || s.SpeakerAt != at {
			t.Fatalf("at %v: live %v, timestamp %v, want %q", at, s.LiveSpeakers, s.SpeakerAt, want)
		}
	}
	a, b := [8]float32{.95}, [8]float32{0, .95}
	push(400*time.Millisecond, a, "")
	push(200*time.Millisecond, a, "~1")
	push(100*time.Millisecond, [8]float32{.94, .88}, "")
	push(300*time.Millisecond, a, "")
	at += time.Second // a gap must not complete a preview
	push(300*time.Millisecond, a, "")
	push(300*time.Millisecond, a, "~1")
	// The second voice qualifies first. It must not take the first number.
	push(time.Second, b, "~2")
	push(2*time.Second, b, "s2")
	m.observeVoiceFrames("t", []speaker.Frame{{End: time.Second, Scores: a}})
	if s := m.Current(); s.SpeakerAt != at || s.LiveSpeakers[SourceSystem] != "s2" {
		t.Fatal("a replayed frame displaced the live speaker")
	}
	push(600*time.Millisecond, a, "~1")
	push(2*time.Second, a, "s1")
	// A brief interruption by a known speaker must not take over the row.
	push(80*time.Millisecond, b, "")
	push(520*time.Millisecond, b, "s2")
	push(time.Second, [8]float32{}, "")
}

func TestLivePreviewPacketPhase(t *testing.T) {
	t.Run("200ms", func(t *testing.T) { checkLivePreviewPacketPhase(t, 200*time.Millisecond, 20*time.Millisecond) })
	t.Run("720ms", func(t *testing.T) { checkLivePreviewPacketPhase(t, 720*time.Millisecond, 10*time.Millisecond) })
}

func checkLivePreviewPacketPhase(t *testing.T, packet, frame time.Duration) {
	for phase := time.Duration(0); phase < packet; phase += 40 * time.Millisecond {
		m := &Manager{id: "t", state: StateRecording, voice: &voiceRun{}, snap: Snapshot{State: StateRecording}}
		start := packet + phase
		seen := 0
		for batch := time.Duration(0); batch < start+2*time.Second; batch += packet {
			var frames []speaker.Frame
			for at := batch; at < batch+packet; at += frame {
				f := speaker.Frame{Start: at, End: at + frame}
				if at >= start && at < start+700*time.Millisecond {
					f.Scores[0] = .95
				}
				frames = append(frames, f)
			}
			m.observeVoiceFrames("t", frames)
			s := m.Current()
			if label := s.LiveSpeakers[SourceSystem]; label != "" {
				seen++
				want := batch + packet
				if want > start+700*time.Millisecond {
					want = start + 600*time.Millisecond
				}
				if label != "~1" || s.SpeakerAt != want {
					t.Errorf("phase %v: got %q at %v, want ~1 at %v", phase, label, s.SpeakerAt, want)
				}
			}
		}
		if seen != 1 {
			t.Errorf("phase %v: got %d previews", phase, seen)
		}
	}
}

func TestCrossingBeforeFadeInModelResponse(t *testing.T) {
	// A returning voice crosses 600 ms inside a 720 ms response. A weak
	// tail can precede a speaker change even if no second slot is clear yet.
	for _, tc := range []struct {
		tail float32
		want string
	}{
		{.34, "s1"}, // Direct silence preserves the crossing.
		{.35, ""},
		{.389, ""}, // Rounded from a replay with a conflicting voice 10 ms after delivery.
	} {
		m := &Manager{id: "t", state: StateRecording, voice: &voiceRun{}, snap: Snapshot{State: StateRecording}}
		const frame = 10 * time.Millisecond
		m.observeVoiceFrames("t", []speaker.Frame{{End: 3 * time.Second, Scores: [8]float32{.95}}})
		// 260 ms of silence, 1050 ms of clear speech, then a 130 ms tail.
		frames := make([]speaker.Frame, 144)
		for i := range frames {
			at := 3*time.Second + time.Duration(i)*frame
			frames[i] = speaker.Frame{Start: at, End: at + frame}
			if i >= 26 && i < 130 {
				frames[i].Scores[0] = .95
			}
		}
		frames[130].Scores[0], frames[131].Scores[0], frames[132].Scores[0] = .701, tc.tail, .037
		m.observeVoiceFrames("t", frames[:72])
		m.observeVoiceFrames("t", frames[72:])
		s := m.Current()
		if got := s.LiveSpeakers[SourceSystem]; got != tc.want || (got != "" && s.SpeakerAt != 3860*time.Millisecond) {
			t.Errorf("tail %.3f: got %q at %v, want %q", tc.tail, got, s.SpeakerAt, tc.want)
		}
		if m.acoustic.slots[0] != "s1" || len(m.acoustic.numbers) != 1 {
			t.Fatalf("tail %.3f changed the confirmed identity", tc.tail)
		}
	}
}

func TestInterruptedCrossingReservesNoNumber(t *testing.T) {
	for _, scores := range [][8]float32{{0, .95}, {.95, .4}, {.6}} {
		m := &Manager{id: "t", state: StateRecording, voice: &voiceRun{}, snap: Snapshot{State: StateRecording}}
		m.observeVoiceFrames("t", []speaker.Frame{
			{End: 600 * time.Millisecond, Scores: [8]float32{.95}},
			{Start: 600 * time.Millisecond, End: 620 * time.Millisecond, Scores: scores},
			{Start: 620 * time.Millisecond, End: 640 * time.Millisecond},
		})
		if m.Current().LiveSpeakers[SourceSystem] != "" || len(m.acoustic.numbers) != 0 {
			t.Errorf("interruption %v reserved %v", scores, m.acoustic.numbers)
		}
	}
}

func TestLivePreviewCannotSpanPause(t *testing.T) {
	start := time.Unix(100, 0)
	now := start
	m := NewManager(Config{Now: func() time.Time { return now }})
	m.id, m.mode, m.state, m.voice = "t", ModeMeeting, StateRecording, &voiceRun{}
	m.snap.State = StateRecording
	m.timeline = newTimeline(m.cfg.Now, start)
	push := func(from, to time.Duration) {
		m.observeVoiceFrames("t", []speaker.Frame{{Start: from, End: to, Scores: [8]float32{.95}}})
	}
	now = now.Add(400 * time.Millisecond)
	push(0, 400*time.Millisecond)
	if err := m.Pause(context.Background(), "t"); err != nil {
		t.Fatal(err)
	}
	now = now.Add(time.Minute)
	// Resume the elapsed clock without opening capture devices.
	m.timeline.NoteResume()
	m.state, m.snap.State = StateRecording, StateRecording
	now = now.Add(200 * time.Millisecond)
	push(400*time.Millisecond, 600*time.Millisecond)
	if got := m.Current().LiveSpeakers[SourceSystem]; got != "" {
		t.Fatalf("carried preview across pause: %q", got)
	}
	now = now.Add(400 * time.Millisecond)
	push(600*time.Millisecond, time.Second)
	if got := m.Current().LiveSpeakers[SourceSystem]; got != "~1" {
		t.Fatalf("fresh preview after resume: %q", got)
	}
}

type heldSpeakerInsert struct {
	store.Meetings
	segmentSpeakerWriter
	started, resume chan struct{}
}

func (s *heldSpeakerInsert) AppendSegments(ctx context.Context, seq int64, rows []store.MeetingSegment) error {
	close(s.started)
	<-s.resume
	return s.Meetings.AppendSegments(ctx, seq, rows)
}

func TestCommitAfterPreviewKeepsTentativeIdentity(t *testing.T) {
	for _, duration := range []time.Duration{400 * time.Millisecond, 600 * time.Millisecond} {
		t.Run(duration.String(), func(t *testing.T) {
			checkCommittedPreview(t, duration, 0)
		})
	}
	for _, tail := range []time.Duration{time.Millisecond, 10 * time.Millisecond, 10*time.Millisecond + time.Nanosecond} {
		t.Run("tail-"+tail.String(), func(t *testing.T) {
			checkCommittedPreview(t, 600*time.Millisecond, tail)
		})
	}
}

func checkCommittedPreview(t *testing.T, duration, tail time.Duration) {
	ctx := context.Background()
	db, err := sqlitestore.Open(ctx, filepath.Join(t.TempDir(), "db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	row, err := db.Meetings().CreateMeeting(ctx, store.Meeting{ID: "t", Mode: store.MeetingModeMeeting, Status: store.MeetingRecording})
	if err != nil {
		t.Fatal(err)
	}
	m := NewManager(Config{Store: db.Meetings()})
	m.id, m.seq, m.state, m.voice = "t", row.Seq, StateRecording, &voiceRun{}
	m.snap = Snapshot{State: StateRecording}
	const frame = 10 * time.Millisecond
	var frames []speaker.Frame
	for at := time.Duration(0); at < duration; at += frame {
		frames = append(frames, speaker.Frame{Start: at, End: at + frame, Scores: [8]float32{.95}})
	}
	m.observeVoiceFrames("t", frames)
	m.commitSegment(Segment{ID: "a", Source: SourceSystem, End: duration + tail, Text: "Hello."}, nil)
	m.segWrites.Wait()
	if m.acoustic.until != duration || m.acoustic.heard[0] != duration {
		t.Fatal("caption tail advanced acoustic evidence")
	}
	check := func(live, display, stored string) {
		t.Helper()
		s := m.Current()
		_, rows, err := db.Meetings().Meeting(ctx, "t")
		if err != nil || len(rows) != 1 || rows[0].Speaker != stored || len(s.Segments) != 1 || s.Segments[0].Speaker != display || s.LiveSpeakers[SourceSystem] != live {
			t.Fatalf("want display %q, stored %q; snapshot %+v rows %+v err %v", display, stored, s, rows, err)
		}
	}
	if duration == 400*time.Millisecond {
		check("", "", "")
		if len(m.acoustic.numbers) != 0 {
			t.Fatalf("commit reserved a number: %v", m.acoustic.numbers)
		}
	} else if tail > frame {
		check("~1", "", "")
	} else {
		check("~1", "~1", "")
	}
	m.observeVoiceFrames("t", []speaker.Frame{{Start: duration, End: 4 * time.Second, Scores: [8]float32{.95}}})
	check("s1", "s1", "s1")
}

func TestSpeakerPromotionDuringInsert(t *testing.T) {
	for _, duration := range []time.Duration{time.Second, 4 * time.Second} {
		t.Run(duration.String(), func(t *testing.T) {
			ctx := context.Background()
			db, err := sqlitestore.Open(ctx, filepath.Join(t.TempDir(), "db"))
			if err != nil {
				t.Fatal(err)
			}
			defer db.Close()
			row, err := db.Meetings().CreateMeeting(ctx, store.Meeting{ID: "t", Mode: store.MeetingModeMeeting, Status: store.MeetingRecording})
			if err != nil {
				t.Fatal(err)
			}
			rec := &heldSpeakerInsert{db.Meetings(), db.Meetings().(segmentSpeakerWriter), make(chan struct{}), make(chan struct{})}
			m := NewManager(Config{Store: rec})
			m.id, m.seq, m.state, m.voice = "t", row.Seq, StateRecording, &voiceRun{}
			m.snap = Snapshot{State: StateRecording}
			m.commitSegment(Segment{ID: "a", Source: SourceSystem, End: time.Second, Text: "Hello."}, nil)
			<-rec.started
			m.observeVoiceFrames("t", []speaker.Frame{{End: duration, Scores: [8]float32{.95}}})
			close(rec.resume)
			m.segWrites.Wait()
			_, rows, err := db.Meetings().Meeting(ctx, "t")
			if err != nil || len(rows) != 1 || rows[0].Text != "Hello." {
				t.Fatalf("insert: %+v, %v", rows, err)
			}
			if duration < speakerHold {
				if m.Current().Segments[0].Speaker != "~1" || rows[0].Speaker != "" {
					t.Fatalf("preview should stay in memory, stored %q", rows[0].Speaker)
				}
			} else if rows[0].Speaker != "s1" {
				t.Fatalf("missing confirmed label after insert: %q", rows[0].Speaker)
			}
		})
	}
}

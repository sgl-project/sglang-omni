package meeting

import (
	"context"
	"encoding/binary"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

func constPCM(n int, v int16) []byte {
	b := make([]byte, 2*n)
	for i := range n {
		binary.LittleEndian.PutUint16(b[2*i:], uint16(v))
	}
	return b
}

type pushed struct {
	stereo []int16
	at     int64
}

func collect(out *[]pushed) func(stereo, mono []byte, at int64) {
	return func(stereo, mono []byte, at int64) {
		s := make([]int16, len(stereo)/2)
		for i := range s {
			s[i] = int16(binary.LittleEndian.Uint16(stereo[2*i:]))
		}
		*out = append(*out, pushed{s, at})
	}
}

// TestMixerLinesUpTracks: frames of both tracks are pushed side by side at
// their archive positions once both tracks reach them; close pushes the rest.
func TestMixerLinesUpTracks(t *testing.T) {
	var out []pushed
	x := newMixer()
	x.attach(collect(&out), nil)
	x.add(SourceMic, constPCM(1600, 1), 1600)
	if len(out) != 0 {
		t.Fatalf("pushed %d before the system track came", len(out))
	}
	x.add(SourceSystem, constPCM(1600, 2), 2400) // from sample 800
	if len(out) != 1 || out[0].at != 0 || len(out[0].stereo) != 2*1600 {
		t.Fatalf("pushed %+v, want samples 0 to 1600", out)
	}
	s := out[0].stereo
	if s[0] != 1 || s[1] != 0 || s[2*800] != 1 || s[2*800+1] != 2 {
		t.Errorf("frames 0 and 800 are %v and %v, want [1 0] and [1 2]", s[0:2], s[1600:1602])
	}
	x.close()
	if len(out) != 2 || out[1].at != 1600 || len(out[1].stereo) != 2*800 || out[1].stereo[0] != 0 || out[1].stereo[1] != 2 {
		t.Fatalf("close pushed %+v, want the system track's last 800 samples", out[1:])
	}
	x.add(SourceMic, constPCM(10, 1), 2410)
	if len(out) != 2 {
		t.Error("pushed after close")
	}
}

// TestMixerGoesOnWithoutALaggingTrack: a silent track delays the mix by
// at most mixLag.
func TestMixerGoesOnWithoutALaggingTrack(t *testing.T) {
	var out []pushed
	x := newMixer()
	x.attach(collect(&out), nil)
	x.add(SourceMic, constPCM(2*asr.SampleRate, 1), 2*asr.SampleRate)
	if len(out) != 1 || len(out[0].stereo) != 2*(2*asr.SampleRate-mixLag) {
		t.Fatalf("pushed %d chunks, want 2 s less mixLag", len(out))
	}
}

// TestMixerGoesOnAtOnceWithoutALostTrack: a track whose capture ended is
// silence the mix does not wait for, the stream told so, until its audio
// comes back.
func TestMixerGoesOnAtOnceWithoutALostTrack(t *testing.T) {
	var out []pushed
	var told [][2]bool
	x := newMixer()
	x.attach(collect(&out), func(mic, system bool) { told = append(told, [2]bool{mic, system}) })
	x.add(SourceMic, constPCM(800, 1), 800)
	x.add(SourceSystem, constPCM(800, 2), 800)
	x.lose(SourceSystem)
	x.add(SourceMic, constPCM(800, 1), 1600)
	if len(out) != 2 || out[1].at != 800 || len(out[1].stereo) != 2*800 || out[1].stereo[1] != 0 {
		t.Fatalf("pushed %+v, want the microphone's 800 samples at once, the system channel silent", out[1:])
	}
	x.add(SourceSystem, constPCM(800, 2), 2400)
	if len(out) != 2 {
		t.Fatal("pushed system audio the microphone has not reached")
	}
	x.add(SourceMic, constPCM(800, 1), 2400)
	if len(out) != 3 || out[2].at != 1600 || out[2].stereo[1] != 2 {
		t.Fatalf("pushed %+v, want both tracks from 1600", out[2:])
	}
	if len(told) != 3 || told[1] != [2]bool{true, false} || told[2] != [2]bool{true, true} {
		t.Errorf("told %v, want both, the microphone alone, then both", told)
	}
}

// TestMergedMeetingSplitsBySpeaker: in a full meeting with a stereo stream,
// the meeting's merged stream recognises both tracks, which have no
// transcriber of their own. Each line goes to the track of its speaker, live
// and after the final pass.
func TestMergedMeetingSplitsBySpeaker(t *testing.T) {
	m, _, mono := liveFixture(t, settings.MeetingTuning{})
	stereo := &liveFakeStreamer{}
	asrFor := m.cfg.ASR
	m.cfg.ASR = func(ctx context.Context, src Source) (TrackASR, error) {
		ta, err := asrFor(ctx, src)
		ta.Stereo = stereo
		return ta, err
	}
	m.mode, m.id = ModeMeeting, "m1"
	m.timeline = newTimeline(time.Now, time.Now())
	for _, mode := range []Mode{ModeSubtitles, ModeRecording} { // a mode change can bring the merged stream
		if !m.startLivePieces("m0", mode).isMerged() {
			t.Fatalf("%s with a stereo stream has separate pieces", mode)
		}
	}
	l := m.startLivePieces("m1", ModeMeeting)
	if !l.isMerged() {
		t.Fatal("a full meeting with a stereo stream has separate pieces")
	}
	m.cfg.livePieces = l
	ctx := context.Background()
	for _, src := range []Source{SourceMic, SourceSystem} {
		if tx, err := m.newTrackTranscriber(ctx, src, "j", nil); err != nil || tx != nil {
			t.Fatalf("the %s track has a transcriber of its own (%v)", src, err)
		}
	}
	if m.merged == nil || m.mix != m.merged.mix || len(stereo.streams) != 1 {
		t.Fatalf("%d stereo streams, want one merged stream for both tracks", len(stereo.streams))
	}
	if got := stereo.reqs[0].Speakers; got != "m1" {
		t.Fatalf("the stereo stream's speakers key = %q, want the meeting's id", got)
	}
	feed := func(to time.Duration) {
		end := int64(samplesAt(to))
		m.mix.add(SourceMic, speechPCM(5*time.Second, asr.SampleRate), end)
		m.mix.add(SourceSystem, speechPCM(5*time.Second, asr.SampleRate), end)
	}
	feed(5 * time.Second)
	st := stereo.streams[0]
	if len(mono.streams) != 0 || len(st.data) != 4*samplesAt(5*time.Second) {
		t.Fatalf("the stereo stream got %d bytes, want 5 s of two channels", len(st.data))
	}
	me := func(label string) []asr.SpeakerSegment { return []asr.SpeakerSegment{{Speaker: label}} }
	st.events <- asr.Event{Kind: asr.EventPiece, Text: "mine", Result: asr.Result{Duration: 4 * time.Second, Segments: me("me")}}
	feed(10 * time.Second)
	st.events <- asr.Event{Kind: asr.EventPiece, Text: "mine theirs", Result: asr.Result{Duration: 9 * time.Second, Segments: me("s1")}}
	feed(15 * time.Second)
	mic, _ := l.take(SourceMic, nil)
	sys, _ := l.take(SourceSystem, nil)
	if len(mic) != 1 || mic[0].Text != "mine" || mic[0].Speaker != "me" || len(sys) != 1 || sys[0].Text != "theirs" || sys[0].Speaker != "s1" {
		t.Fatalf("pieces %+v / %+v, want mine on the microphone, s1's on the system track", mic, sys)
	}
}

// TestMixerKeepsAudioUntilAttached: mic audio from before the system stream
// opens reaches the stream from the meeting start. After a long wait, only
// the last mixHold is kept.
func TestMixerKeepsAudioUntilAttached(t *testing.T) {
	var out []pushed
	x := newMixer()
	x.add(SourceMic, constPCM(2*asr.SampleRate, 1), 2*asr.SampleRate)
	x.add(SourceSystem, constPCM(asr.SampleRate, 2), 2*asr.SampleRate) // the system track's first second
	x.attach(collect(&out), nil)
	if len(out) != 1 || out[0].at != 0 || len(out[0].stereo) != 2*2*asr.SampleRate || out[0].stereo[1] != 0 || out[0].stereo[2*asr.SampleRate+1] != 2 {
		t.Fatalf("attach pushed %d chunks, want 2 s from 0, the system track's from 1 s", len(out))
	}
	y := newMixer()
	y.add(SourceMic, constPCM(3*60*asr.SampleRate, 1), 3*60*asr.SampleRate)
	if y.base != 3*60*asr.SampleRate-mixHold {
		t.Errorf("waiting, it keeps from %d, want the last mixHold", y.base)
	}
}

// TestMergedPiecesAfterAGap: when merged pieces stop at a gap, take still
// returns each track its own lines up to the gap. The final pass recognises
// both tracks from there and keeps the mic lines.
func TestMergedPiecesAfterAGap(t *testing.T) {
	l := &livePieces{merged: true, tracks: map[Source]*pieceTrack{SourceSystem: {}}}
	s := time.Second
	l.add(Segment{Source: SourceMic, Speaker: "me", Start: 0, End: 5 * s, Text: "mine"})
	l.add(Segment{Source: SourceSystem, Speaker: "s1", Start: 5 * s, End: 10 * s, Text: "theirs"})
	l.add(Segment{Source: SourceSystem, Speaker: "s1", Start: 20 * s, End: 25 * s, Text: "after the gap"})
	mic, micFrom := l.take(SourceMic, nil)
	sys, sysFrom := l.take(SourceSystem, nil)
	if len(mic) != 1 || mic[0].Text != "mine" || len(sys) != 1 || micFrom != samplesAt(10*s) || sysFrom != micFrom {
		t.Errorf("mic %+v from %d, system %+v from %d; want each its line, both from 10 s", mic, micFrom, sys, sysFrom)
	}
	if !l.has(SourceMic) || l.scanFrom(SourceMic, func(int, int) bool { return true }) != samplesAt(10*s) {
		t.Error("the microphone's pass does not start where the merged pieces stop")
	}
}

// TestFirstPieceStartsTheTrack: the first piece may start late because the
// stream opened after the archive started; later pieces continue from it.
func TestFirstPieceStartsTheTrack(t *testing.T) {
	l := &livePieces{tracks: map[Source]*pieceTrack{SourceSystem: {}}}
	s := time.Second
	l.add(Segment{Source: SourceSystem, Start: 3300 * time.Millisecond, End: 8 * s, Text: "one"})
	l.add(Segment{Source: SourceSystem, Start: 8 * s, End: 12 * s, Text: "two"})
	if head, from := l.take(SourceSystem, nil); len(head) != 2 || from != samplesAt(12*s) {
		t.Errorf("pieces %+v up to %d, want both, up to 12 s", head, from)
	}
	// Speech before the first piece (the stream looped and restarted): recognise from 0.
	if head, from := l.take(SourceSystem, []vad.Segment{{Start: 0, End: samplesAt(s)}}); len(head) != 0 || from != 0 {
		t.Errorf("speech before the first piece: pieces %+v from %d, want all again from 0", head, from)
	}
	// Late first piece in a merged stream (the mixer dropped audio): the
	// pieces stop and the final pass recognises both tracks from 0.
	m := &livePieces{merged: true, tracks: map[Source]*pieceTrack{SourceSystem: {}}}
	m.add(Segment{Source: SourceMic, Speaker: "me", Start: 5 * s, End: 8 * s, Text: "mine"})
	if head, from := m.take(SourceMic, nil); len(head) != 0 || from != 0 {
		t.Errorf("merged, late: pieces %+v from %d, want none, from 0", head, from)
	}
}

// TestKeepLiveRecognisesNothing: with keepLive (LiveOnly) the final pass
// recognises nothing, marks the meeting done and drops the recording per
// the privacy settings. Reprocess transcript (no keepLive) recognises it.
func TestKeepLiveRecognisesNothing(t *testing.T) {
	for _, keep := range []bool{true, false} {
		m, file, _ := liveFixture(t, settings.MeetingTuning{})
		cfg := m.cfg
		cfg.Dir = t.TempDir()
		cfg.Privacy = func() settings.Privacy { return settings.Privacy{KeepHistory: true} }
		cfg.keepLive = keep
		ctx := context.Background()
		mt, err := cfg.Store.CreateMeeting(ctx, store.Meeting{ID: "m1", Status: store.MeetingFinishing, Mode: toStoreMode(ModeSubtitles), Audio: "m1"}) // Recording mode always keeps its audio
		if err != nil {
			t.Fatal(err)
		}
		a := newArchive(filepath.Join(cfg.Dir, "m1"))
		if err := a.Write(SourceSystem, tonePCMSamples(rateSamples(30*time.Second))); err != nil {
			t.Fatal(err)
		}
		if err := a.Close(); err != nil {
			t.Fatal(err)
		}
		if err := FinalizePass(ctx, cfg, mt, nil); err != nil {
			t.Fatal(err)
		}
		got, _, err := cfg.Store.Meeting(ctx, "m1")
		if err != nil {
			t.Fatal(err)
		}
		if n := calls(file); (n == 0) != keep || got.Status != store.MeetingDone || got.Audio != "" {
			t.Errorf("keepLive %t: recognised %d times, %s, audio %q; want none only when kept, done, no recording", keep, n, got.Status, got.Audio)
		}
		if _, err := os.Stat(filepath.Join(cfg.Dir, "m1")); !os.IsNotExist(err) {
			t.Errorf("keepLive %t: the recording is still there (%v)", keep, err)
		}
	}
}

// TestMergedLiveLines: merged live text shows on the track of its speaker.
// A committed "me" line is kept even though the system live text held it a
// moment before; it is not dropped as an echo.
func TestMergedLiveLines(t *testing.T) {
	m, _, _ := liveFixture(t, settings.MeetingTuning{})
	said := "we meet on wednesday at three to talk about the budget"
	stereo := &liveFakeStreamer{partial: said}
	asrFor := m.cfg.ASR
	m.cfg.ASR = func(ctx context.Context, src Source) (TrackASR, error) {
		ta, err := asrFor(ctx, src)
		ta.Stereo, ta.SentencePieces = stereo, true
		return ta, err
	}
	m.mode = ModeMeeting
	m.timeline = newTimeline(time.Now, time.Now())
	m.tracks = map[Source]*track{SourceSystem: {src: SourceSystem}}
	ctx := context.Background()
	if _, err := m.newTrackTranscriber(ctx, SourceSystem, "j1", m.tracks[SourceSystem]); err != nil {
		t.Fatal(err)
	}
	at := time.Duration(0)
	feed := func(time.Duration) {
		at += time.Second
		end := int64(samplesAt(at))
		m.mix.add(SourceMic, speechPCM(time.Second, asr.SampleRate), end)
		m.mix.add(SourceSystem, silencePCM(time.Second, asr.SampleRate), end)
	}
	st := stereo.streams[0]
	partial := func(by string) (string, string) {
		st.events <- asr.Event{Kind: asr.EventPartial, Text: said, Result: asr.Result{Segments: []asr.SpeakerSegment{{Speaker: by}}}}
		feed(time.Second)
		m.mu.Lock()
		defer m.mu.Unlock()
		src := SourceSystem
		if by == "me" {
			src = SourceMic
		}
		return m.snap.Live[src], m.snap.LiveSpeakers[src]
	}
	if live, who := partial("me"); live != said || who != "me" {
		t.Fatalf("live %q by %q, want mine on the microphone", live, who)
	}
	// Speaker not yet known as "me": the live text is on the system track when the line commits.
	if live, who := partial("s1"); live != said || who != "s1" {
		t.Fatalf("live %q by %q, want s1's on the system track", live, who)
	}
	if !m.Current().StreamSpeakers {
		t.Fatal("the stream's live speakers are not marked current")
	}
	st.events <- asr.Event{Kind: asr.EventPiece, Text: said, Result: asr.Result{Duration: time.Second, Segments: []asr.SpeakerSegment{{Speaker: "me"}}}}
	feed(3 * time.Second)
	m.mu.Lock()
	defer m.mu.Unlock()
	if n := len(m.snap.Segments); n != 1 || m.snap.Segments[0].Source != SourceMic || m.snap.Segments[0].Speaker != "me" {
		t.Fatalf("lines %+v, want my line", m.snap.Segments)
	}
}

// TestPowerSavingRunsOneSpeakerLabeller: a Power-saving meeting
// (TrackASR.Stereo) names its speakers in the merged stream, subtitles
// included, so the live speaker model never starts in it, even between
// merged streams, and a settings change does not clear the stream's labels.
// A meeting on the speech model starts it.
func TestPowerSavingRunsOneSpeakerLabeller(t *testing.T) {
	for _, ane := range []bool{false, true} {
		m, _, _ := liveFixture(t, settings.MeetingTuning{})
		model := &voiceTestModel{ready: make(chan struct{}), entered: make(chan struct{}, 1)}
		m.cfg.SpeakerModel = model
		m.cfg.Settings = func() settings.Meeting { return settings.Meeting{LiveSpeakers: true} }
		if ane {
			asrFor := m.cfg.ASR
			m.cfg.ASR = func(ctx context.Context, src Source) (TrackASR, error) {
				ta, err := asrFor(ctx, src)
				ta.Stereo = &liveFakeStreamer{}
				return ta, err
			}
		}
		m.mode, m.state = ModeSubtitles, StateRecording
		m.snap = Snapshot{State: StateRecording, LiveSpeakers: map[Source]string{SourceSystem: "s1"}}
		m.timeline = newTimeline(time.Now, time.Now())
		if _, err := m.newTrackTranscriber(context.Background(), SourceSystem, "j1", nil); err != nil {
			t.Fatal(err)
		}
		if (m.mix != nil) != ane {
			t.Fatalf("Power-saving %t: subtitles in the merged stream %t", ane, m.mix != nil)
		}
		m.mix = nil // between merged streams: the route still says who labels
		m.mode = ModeMeeting
		m.mu.Lock()
		run := m.speakerRunLocked()
		m.mu.Unlock()
		if run != nil {
			run.close()
		}
		if (run == nil) != ane {
			t.Fatalf("Power-saving %t: speaker model started %t", ane, run != nil)
		}
		m.RefreshLiveSpeakers()
		if got := m.Current().LiveSpeakers[SourceSystem]; (got == "s1") != ane {
			t.Errorf("Power-saving %t: live speaker after a settings change = %q", ane, got)
		}
	}
}

// TestMergedFinalPassKeepsLiveSpeakers: the final pass of a merged meeting
// keeps its live lines and the numbers the stream gave them, so names saved
// by number stay on the same voice, a short reply's and overlapping voices'
// too; only the audio after them is recognised.
func TestMergedFinalPassKeepsLiveSpeakers(t *testing.T) {
	m, file, _ := liveFixture(t, settings.MeetingTuning{})
	cfg := m.cfg
	cfg.Dir = t.TempDir()
	cfg.Privacy = func() settings.Privacy { return settings.Privacy{KeepHistory: true} }
	cfg.preserveLiveSpeakers = true
	ctx := context.Background()
	mt, err := cfg.Store.CreateMeeting(ctx, store.Meeting{ID: "m1", Status: store.MeetingFinishing, Mode: toStoreMode(ModeMeeting), Audio: "m1", Speakers: `{"s2":"Alice","s3":"Bob"}`})
	if err != nil {
		t.Fatal(err)
	}
	s := time.Second
	lines := []Segment{
		{Source: SourceSystem, Speaker: "s1", Start: 0, End: 4 * s, Text: "first"},
		{Source: SourceSystem, Speaker: "s2", Start: 4 * s, End: 8 * s, Text: "second"},
		{Source: SourceSystem, Speaker: "s3", Start: 8 * s, End: 8400 * time.Millisecond, Text: "ok"},
		{Source: SourceMic, Speaker: "me", Start: 8400 * time.Millisecond, End: 10 * s, Text: "mine"},
		{Source: SourceSystem, Speaker: "s1", Start: 10 * s, End: 14 * s, Text: "first again"},
		{Source: SourceSystem, Speaker: "s2", Start: 13600 * time.Millisecond, End: 15 * s, Text: "over it"},
	}
	l := &livePieces{meeting: "m1", merged: true, tracks: map[Source]*pieceTrack{SourceSystem: {}}}
	var rows []store.MeetingSegment
	for i, seg := range lines {
		l.add(seg)
		row := segmentToStore(seg, seg.Source)
		row.Idx, row.Final = i, false // as the live pieces wrote them
		rows = append(rows, row)
	}
	if err := cfg.Store.AppendSegments(ctx, mt.Seq, rows); err != nil {
		t.Fatal(err)
	}
	cfg.livePieces = l
	a := newArchive(filepath.Join(cfg.Dir, "m1"))
	for _, src := range []Source{SourceMic, SourceSystem} {
		if err := a.Write(src, tonePCMSamples(rateSamples(20*s))); err != nil {
			t.Fatal(err)
		}
	}
	if err := a.Close(); err != nil {
		t.Fatal(err)
	}
	if err := FinalizePass(ctx, cfg, mt, nil); err != nil {
		t.Fatal(err)
	}
	_, got, err := cfg.Store.Meeting(ctx, "m1")
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]string{"first": "s1", "second": "s2", "ok": "s3", "mine": "me", "first again": "s1", "over it": "s2"}
	for _, row := range got {
		if w, ok := want[row.Text]; ok {
			if row.Speaker != w {
				t.Errorf("%q by %q, want %q", row.Text, row.Speaker, w)
			}
			delete(want, row.Text)
		} else if row.StartMS < 14000 {
			t.Errorf("%q at %d ms: audio the live lines cover was recognised again", row.Text, row.StartMS)
		}
	}
	if len(want) != 0 || calls(file) == 0 {
		t.Errorf("live lines lost %v; the rest recognised %d times", want, calls(file))
	}
}

// refusingStore turns every matched save away, as a concurrent rename does.
type refusingStore struct{ store.Meetings }

func (refusingStore) SaveMatchedTracks(context.Context, store.Meeting, []store.MeetingSegment, map[store.SegmentSource]store.MatchedTrack) (bool, error) {
	return false, nil
}

// TestKeepLiveRetriesAfterAConcurrentEdit: when Keep the live transcript
// cannot file the meeting (a rename landed meanwhile), the meeting is left to
// retry with its recording, not stuck finishing.
func TestKeepLiveRetriesAfterAConcurrentEdit(t *testing.T) {
	m, _, _ := liveFixture(t, settings.MeetingTuning{})
	cfg := m.cfg
	cfg.Dir = t.TempDir()
	cfg.Privacy = func() settings.Privacy { return settings.Privacy{KeepHistory: true} }
	cfg.keepLive = true
	ctx := context.Background()
	mt, err := cfg.Store.CreateMeeting(ctx, store.Meeting{ID: "m1", Status: store.MeetingFinishing, Mode: toStoreMode(ModeMeeting), Audio: "m1"})
	if err != nil {
		t.Fatal(err)
	}
	real := cfg.Store
	cfg.Store = refusingStore{real}
	if err := FinalizePass(ctx, cfg, mt, nil); !errors.Is(err, ErrFinalizeRetry) {
		t.Fatalf("FinalizePass = %v, want a retry", err)
	}
	got, _, err := real.Meeting(ctx, "m1")
	if err != nil {
		t.Fatal(err)
	}
	if got.Status != store.MeetingInterrupted || got.Audio != "m1" {
		t.Errorf("status %s, audio %q; want interrupted with its recording", got.Status, got.Audio)
	}
}

// TestMergedStreamEndClearsLiveText: when the merged stream ends (a pause, or
// a switch to one track), both tracks' live text and the stream's speakers go.
func TestMergedStreamEndClearsLiveText(t *testing.T) {
	m, _, _ := liveFixture(t, settings.MeetingTuning{})
	stereo := &liveFakeStreamer{partial: "mine"}
	asrFor := m.cfg.ASR
	m.cfg.ASR = func(ctx context.Context, src Source) (TrackASR, error) {
		ta, err := asrFor(ctx, src)
		ta.Stereo, ta.SentencePieces = stereo, true
		return ta, err
	}
	m.mode = ModeMeeting
	m.timeline = newTimeline(time.Now, time.Now())
	m.tracks = map[Source]*track{SourceSystem: {src: SourceSystem}}
	ctx := context.Background()
	if _, err := m.newTrackTranscriber(ctx, SourceSystem, "j1", m.tracks[SourceSystem]); err != nil {
		t.Fatal(err)
	}
	tx := m.merged
	stereo.streams[0].events <- asr.Event{Kind: asr.EventPartial, Text: "mine", Result: asr.Result{Segments: []asr.SpeakerSegment{{Speaker: "me"}}}}
	m.mix.add(SourceMic, speechPCM(time.Second, asr.SampleRate), int64(samplesAt(time.Second)))
	m.mix.add(SourceSystem, silencePCM(time.Second, asr.SampleRate), int64(samplesAt(time.Second)))
	if s := m.Current(); s.Live[SourceMic] == "" || !s.StreamSpeakers {
		t.Fatalf("no live text of mine: %+v", s)
	}
	_ = tx.finish(ctx)
	if m.merged != nil || m.mix != nil {
		t.Error("the meeting keeps the ended stream")
	}
	if s := m.Current(); len(s.Live) != 0 || len(s.LiveSpeakers) != 0 || s.StreamSpeakers {
		t.Errorf("after the stream: live %v, speakers %v, stream's %t", s.Live, s.LiveSpeakers, s.StreamSpeakers)
	}
}

// TestMixerOnlyWaitsForTheModesTracks: a track the mode does not record is
// silence the mix never waits for; the stream is told which channels carry
// audio, at once and on a mode change, and a track the mode records again
// is waited for from there.
func TestMixerOnlyWaitsForTheModesTracks(t *testing.T) {
	var out []pushed
	var told [][2]bool
	x := newMixerFor(ModeSubtitles)
	x.attach(collect(&out), func(mic, system bool) { told = append(told, [2]bool{mic, system}) })
	x.add(SourceSystem, constPCM(800, 1), 800)
	if len(out) != 1 || len(out[0].stereo) != 2*800 {
		t.Fatalf("pushed %d chunks, want the system track's 800 samples at once", len(out))
	}
	x.setTracks(true, true)
	x.add(SourceSystem, constPCM(800, 1), 1600)
	if len(out) != 1 {
		t.Fatal("pushed system audio the microphone has not reached")
	}
	x.add(SourceMic, constPCM(800, 2), 1600)
	if len(out) != 2 || out[1].at != 800 || out[1].stereo[0] != 2 {
		t.Fatalf("pushed %+v, want both tracks from 800", out[1:])
	}
	if len(told) != 2 || told[0] != [2]bool{false, true} || told[1] != [2]bool{true, true} {
		t.Errorf("told %v, want the system channel, then both", told)
	}
}

// toldStream is a fake stream that records the channels it is told.
type toldStream struct {
	*liveFakeStream
	told *[][2]bool
}

func (s toldStream) SetChannels(mic, system bool) error {
	*s.told = append(*s.told, [2]bool{mic, system})
	return nil
}

type toldStreamer struct {
	liveFakeStreamer
	told [][2]bool
}

func (f *toldStreamer) Open(ctx context.Context, req asr.StreamRequest) (asr.Stream, error) {
	st, err := f.liveFakeStreamer.Open(ctx, req)
	return toldStream{st.(*liveFakeStream), &f.told}, err
}

// TestLiveTellsAReopenedStreamItsChannels: a stream Live reopens (after an
// error) is told the channels the last one was.
func TestLiveTellsAReopenedStreamItsChannels(t *testing.T) {
	ctx := context.Background()
	f := &toldStreamer{}
	l := &Live{Streamer: f, KeepStream: true}
	if err := l.Open(ctx); err != nil {
		t.Fatal(err)
	}
	l.SetChannels(false, true)
	l.stream, l.reopen = nil, true // the stream failed
	if err := l.Push(ctx, speechPCM(100*time.Millisecond, asr.SampleRate)); err != nil {
		t.Fatal(err)
	}
	if len(f.streams) != 2 || len(f.told) != 2 || f.told[1] != [2]bool{false, true} {
		t.Errorf("%d streams told %v, want the reopened one told the system channel", len(f.streams), f.told)
	}
}

// TestMixerDropsATrackTheModeStops: audio of a track the mode does not record
// never reaches the stream, which was told that channel is silence: what it
// had buffered ahead of the other track goes when it stops, and what it adds
// after is ignored.
func TestMixerDropsATrackTheModeStops(t *testing.T) {
	var out []pushed
	x := newMixer()
	x.attach(collect(&out), nil)
	x.add(SourceMic, constPCM(1600, 5), 1600) // the microphone runs ahead
	x.add(SourceSystem, constPCM(800, 1), 800)
	x.setTracks(false, true)
	x.add(SourceMic, constPCM(800, 5), 2400)
	x.add(SourceSystem, constPCM(1600, 1), 2400)
	x.close()
	if len(out) < 2 || out[1].at != 800 {
		t.Fatalf("pushed %d chunks, want the system track's from 800", len(out))
	}
	for _, p := range out[1:] {
		for i := 0; i < len(p.stereo); i += 2 {
			if p.stereo[i] != 0 {
				t.Fatalf("microphone audio at %d after it stopped", p.at+int64(i/2))
			}
		}
	}
}

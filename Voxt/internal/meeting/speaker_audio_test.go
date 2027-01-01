package meeting

import (
	"context"
	"path/filepath"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/speaker"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

type voiceTestModel struct {
	ready   <-chan struct{}
	entered chan struct{}
	at      time.Duration
}

func (m *voiceTestModel) Open(ctx context.Context) (speaker.Stream, error) {
	select {
	case m.entered <- struct{}{}:
	default:
	}
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-m.ready:
		return m, nil
	}
}
func (m *voiceTestModel) Push(_ context.Context, pcm []byte) ([]speaker.Frame, error) {
	end := m.at + pcmDuration(pcm)
	var frames []speaker.Frame
	for m.at < end {
		scores := [8]float32{0.99, 0, 0, 0}
		if m.at >= 10*time.Second {
			scores = [8]float32{0, 0.99, 0, 0}
		}
		next := min(m.at+80*time.Millisecond, end)
		frames = append(frames, speaker.Frame{Start: m.at, End: next, Scores: scores})
		m.at = next
	}
	return frames, nil
}
func (m *voiceTestModel) Close() error { return nil }

type fixedVoiceFrames []speaker.Frame

func (f fixedVoiceFrames) Push(context.Context, []byte) ([]speaker.Frame, error) { return f, nil }
func (fixedVoiceFrames) Close() error                                            { return nil }

func TestCaptionTailAcrossCapturePackets(t *testing.T) {
	const ms = time.Millisecond
	var frames fixedVoiceFrames
	for at := time.Duration(0); at < 600*ms; at += 10 * ms {
		frames = append(frames, speaker.Frame{Start: at, End: at + 10*ms, Scores: [8]float32{0.95}})
	}
	continuous := []voiceAnchor{{end: 595 * ms}}
	paused := []voiceAnchor{{end: 593 * ms}, {input: 593 * ms, end: 595 * ms, padding: true}}
	for _, tc := range []struct {
		name               string
		anchors            []voiceAnchor
		at                 time.Duration
		padding            bool
		until, heard, tail time.Duration
	}{
		{"continuous", continuous, 595 * ms, false, 600 * ms, 600 * ms, 10 * ms},
		{"gap", continuous, 610 * ms, false, 615 * ms, 600 * ms, 5 * ms},
		{"drain", continuous, 0, true, 595 * ms, 595 * ms, 5 * ms},
		{"resume", paused, 593 * ms, false, 598 * ms, 598 * ms, 5 * ms},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var v acousticSpeakers
			r := voiceRun{
				ctx:     context.Background(),
				input:   595 * ms,
				anchors: tc.anchors,
				update:  func(batch []speaker.Frame) { v.add(batch) },
			}
			p := voicePacket{at: tc.at, pcm: make([]byte, asr.BytesPerSecond/200)}
			if err := r.push(frames, p, tc.padding); err != nil {
				t.Fatal(err)
			}
			if v.slotForRange(0, tc.until+tc.tail) != 0 || v.slotForRange(0, tc.until+tc.tail+1) != -1 {
				t.Fatalf("expected exactly %v of caption tolerance", tc.tail)
			}
			if v.until != tc.until || v.heard[0] != tc.heard {
				t.Fatalf("until=%v heard=%v", v.until, v.heard[0])
			}
		})
	}
}

func TestSpeakerQueueIsBoundedWhileModelLoads(t *testing.T) {
	model := &voiceTestModel{ready: make(chan struct{}), entered: make(chan struct{}, 1)}
	warnings := make(chan string, 1)
	run := newVoiceRun(model, func([]speaker.Frame) { t.Error("unloaded model produced frames") }, func(s string) { warnings <- s })
	defer run.close()
	<-model.entered
	// No inference result is needed for this producer to return. The
	// classifier stops at its limit rather than blocking ASR/capture.
	run.offer(0, make([]byte, asr.BytesPerSecond*40))
	select {
	case <-run.done:
	case <-time.After(5 * time.Second):
		t.Fatal("overflow did not cancel the loading model")
	}
	if run.bytes.Load() != 0 {
		t.Fatal("failed classifier retained queued audio")
	}
	select {
	case <-warnings:
	default:
		t.Fatal("missing classifier failure warning")
	}
}

func TestFinishWithQueuedSpeakerAudio(t *testing.T) {
	for _, scenario := range []string{"slow load", "stalled", "no audio"} {
		t.Run(scenario, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				m, _, _ := liveFixture(t, settings.MeetingTuning{})
				m.cfg.Dir = t.TempDir()
				m.cfg.System = &speakerTestCapture{stopped: make(chan struct{})}
				m.cfg.Mic = &speakerTestCapture{stopped: make(chan struct{})}
				m.cfg.Settings = func() settings.Meeting {
					return settings.Meeting{LiveSpeakers: true, NoFinalPass: true, NoAutoSummary: true}
				}
				ready := make(chan struct{})
				model := &voiceTestModel{ready: ready}
				m.cfg.SpeakerModel = model
				var warned bool
				m.cfg.Warn = func(msg string) { warned = true }
				ctx := t.Context()
				id, err := m.Start(ctx, StartRequest{Mode: ModeMeeting})
				if err != nil {
					t.Fatal(err)
				}
				m.commitSegment(Segment{
					Source: SourceSystem, Start: 26 * time.Second, End: 30 * time.Second,
					Text: "Please keep the final speaker label on this line.", Final: true,
				}, nil)
				m.segWrites.Wait()
				if scenario != "no audio" {
					m.voice.offer(0, make([]byte, speakerQueueBytes))
				}
				if scenario == "slow load" {
					time.AfterFunc(3*time.Second, func() { close(ready) })
				}
				start := time.Now()
				elapsed := m.timeline.Elapsed()
				if err := m.Finish(ctx, id); err != nil {
					t.Fatal(err)
				}
				mt, rows, err := m.cfg.Store.Meeting(ctx, id)
				if err != nil || len(rows) != 1 || rows[0].Text == "" || mt.DurationMS != elapsed.Milliseconds() {
					t.Fatalf("duration=%d rows=%+v err=%v", mt.DurationMS, rows, err)
				}
				switch scenario {
				case "no audio":
					if warned || time.Since(start) != 0 {
						t.Fatalf("unused classifier: warned=%v wait=%v", warned, time.Since(start))
					}
				case "stalled":
					if !warned || rows[0].Speaker != "" || time.Since(start) != 10*time.Second {
						t.Fatalf("stalled: warned=%v speaker=%q wait=%v", warned, rows[0].Speaker, time.Since(start))
					}
				case "slow load":
					// The last four seconds belong to the second voice; padding has no caption.
					if warned || rows[0].Speaker != "s2" || model.at != 30*time.Second+1200*time.Millisecond {
						t.Fatalf("slow load: warned=%v speaker=%q processed=%v", warned, rows[0].Speaker, model.at)
					}
				}
			})
		})
	}
}

func TestManagerSpeakersWhileRecording(t *testing.T) {
	ctx := context.Background()
	db, err := sqlitestore.Open(ctx, filepath.Join(t.TempDir(), "db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	row, err := db.Meetings().CreateMeeting(ctx, store.Meeting{ID: "voices", Mode: store.MeetingModeMeeting, Status: store.MeetingRecording})
	if err != nil {
		t.Fatal(err)
	}
	ready := make(chan struct{})
	model := &voiceTestModel{ready: ready, entered: make(chan struct{}, 1)}
	now := time.Unix(1700000002, 0)
	m := NewManager(Config{Store: db.Meetings(), Now: func() time.Time { return now }, SpeakerModel: model, Settings: func() settings.Meeting { return settings.Meeting{LiveSpeakers: true} }})
	m.id, m.seq, m.mode, m.state = "voices", row.Seq, ModeMeeting, StateRecording
	m.snap = Snapshot{ID: "voices", State: StateRecording}
	m.timeline = newTimeline(m.cfg.Now, now)
	m.mu.Lock()
	run := m.speakerRunLocked()
	m.mu.Unlock()
	defer run.close()
	<-model.entered
	// Fast recognition commits text while speaker model loading is held.
	m.commitSegment(Segment{ID: "a", Source: SourceSystem, Start: 0, End: 4 * time.Second, Text: "First voice."}, nil)
	m.segWrites.Wait()
	m.commitSegment(Segment{ID: "b", Source: SourceSystem, Start: 10 * time.Second, End: 14 * time.Second, Text: "Second voice."}, nil)
	m.segWrites.Wait()
	if len(m.Current().Segments) != 2 {
		t.Fatal("speaker loading blocked transcription")
	}
	if err := db.Meetings().UpdateSegmentTranslation(ctx, row.Seq, 0, "第一位。"); err != nil {
		t.Fatal(err)
	}
	run.offer(0, make([]byte, asr.BytesPerSecond*20))
	close(ready)
	drainCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	run.drain(drainCtx)
	if drainCtx.Err() != nil {
		t.Fatal(drainCtx.Err())
	}
	snapshot := m.Current()
	if snapshot.Segments[0].Speaker != "s1" || snapshot.Segments[1].Speaker != "s2" || snapshot.LiveSpeakers[SourceSystem] != "s2" {
		t.Fatalf("audio IDs lost: %+v", snapshot)
	}
	if len(snapshot.Speakers) != 0 {
		t.Fatalf("one line per voice was enough to assign names: %+v", snapshot.Speakers)
	}
	// Recognition delivers the other two lines after the classifier.
	m.commitSegment(Segment{ID: "c", Source: SourceSystem, Start: 5 * time.Second, End: 9 * time.Second, Text: "First again."}, nil)
	m.segWrites.Wait()
	m.commitSegment(Segment{ID: "d", Source: SourceSystem, Start: 15 * time.Second, End: 19 * time.Second, Text: "Second again."}, nil)
	m.segWrites.Wait()
	// The normal automatic final pass must not replace established IDs
	// with plain text or the four-slot post-meeting diarizer.
	m.cfg.ASR = func(context.Context, Source) (TrackASR, error) {
		t.Error("final ASR replaced live acoustic rows")
		return TrackASR{}, nil
	}
	m.cfg.Settings = func() settings.Meeting { return settings.Meeting{LiveSpeakers: true, NoAutoSummary: true} }
	m.cfg.Dir = t.TempDir()
	m.timeline = newTimeline(m.cfg.Now, now.Add(-3*time.Minute))
	ended := make(chan struct{}, 1)
	m.Subscribe(func(s Snapshot) {
		if s.State == StateIdle {
			select {
			case ended <- struct{}{}:
			default:
			}
		}
	})
	if err := m.Finish(ctx, "voices"); err != nil {
		t.Fatal(err)
	}
	select {
	case <-ended:
	case <-time.After(5 * time.Second):
		t.Fatal("automatic finalization did not end")
	}
	_, segs, err := db.Meetings().Meeting(ctx, "voices")
	if err != nil || len(segs) != 4 || segs[0].Speaker != "s1" || segs[1].Speaker != "s2" || segs[0].Text != "First voice." || segs[0].Translation != "第一位。" {
		t.Fatalf("stored labels overwrote text/translation: %+v, %v", segs, err)
	}
}

type speakerResumeCapture struct {
	stopped  chan struct{}
	once     sync.Once
	observed chan struct{}
}

func (c *speakerResumeCapture) Record(ctx context.Context, id string, _ proto.CaptureParams, fn func(session.AudioEvent)) (proto.CaptureResult, error) {
	if c.observed != nil {
		// Deliver speech before Started, while Resume still opens its tracks.
		fn(session.AudioEvent{PCM: &proto.PCMParams{Job: id, Data: make([]byte, asr.BytesPerSecond)}})
		select {
		case <-c.observed:
		case <-ctx.Done():
			return proto.CaptureResult{}, ctx.Err()
		}
		c.observed = nil
	}
	fn(session.AudioEvent{Started: &proto.CaptureStartedParams{Job: id, SampleRate: asr.SampleRate}})
	for {
		select {
		case <-ctx.Done():
			return proto.CaptureResult{}, ctx.Err()
		case <-c.stopped:
			return proto.CaptureResult{}, nil
		}
	}
}

func (c *speakerResumeCapture) Stop(context.Context, string) error {
	c.once.Do(func() { close(c.stopped) })
	return nil
}

// Resume must label the first speech after a pause. The first packet arrives
// before the capture reports Started, and the snapshot wait makes the classifier
// finish before Resume can return.
func TestResumeKeepsFirstSpeakerFrames(t *testing.T) {
	ctx := context.Background()
	m, _, _ := liveFixture(t, settings.MeetingTuning{})
	m.cfg.Dir = t.TempDir()
	ready := make(chan struct{})
	close(ready)
	system := &speakerResumeCapture{stopped: make(chan struct{})}
	mic := &speakerTestCapture{stopped: make(chan struct{})}
	m.cfg.System = system
	m.cfg.Mic = mic
	m.cfg.Settings = func() settings.Meeting {
		return settings.Meeting{LiveSpeakers: true, NoAutoSummary: true, NoFinalPass: true}
	}
	m.cfg.SpeakerModel = &voiceTestModel{ready: ready}
	id, err := m.Start(ctx, StartRequest{Mode: ModeMeeting})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = m.Discard(ctx, id) })
	if err := m.Pause(ctx, id); err != nil {
		t.Fatal(err)
	}
	observed := make(chan struct{})
	var observedOnce sync.Once
	armed := false
	cancel := m.Subscribe(func(s Snapshot) {
		if armed && (s.State == StatePaused || s.LiveSpeakers[SourceSystem] != "") {
			observedOnce.Do(func() { close(observed) })
		}
	})
	defer cancel()
	armed = true
	system.stopped = make(chan struct{})
	system.once = sync.Once{}
	system.observed = observed
	mic.stopped = make(chan struct{})
	mic.once = sync.Once{}
	if err := m.Resume(ctx, id); err != nil {
		t.Fatal(err)
	}
	if got := m.Current().LiveSpeakers[SourceSystem]; got != "~1" {
		t.Fatalf("first speaker frames after Resume were dropped: live speakers=%v", m.Current().LiveSpeakers)
	}
}

type speakerTestCapture struct {
	input   chan []byte
	stopped chan struct{}
	once    sync.Once
}

func (c *speakerTestCapture) Record(ctx context.Context, id string, _ proto.CaptureParams, fn func(session.AudioEvent)) (proto.CaptureResult, error) {
	fn(session.AudioEvent{Started: &proto.CaptureStartedParams{Job: id, SampleRate: asr.SampleRate}})
	for {
		select {
		case <-ctx.Done():
			return proto.CaptureResult{}, ctx.Err()
		case <-c.stopped:
			return proto.CaptureResult{}, nil
		case pcm := <-c.input:
			fn(session.AudioEvent{PCM: &proto.PCMParams{Job: id, Data: pcm}})
		}
	}
}
func (c *speakerTestCapture) Stop(context.Context, string) error {
	c.once.Do(func() { close(c.stopped) })
	return nil
}

type speakerBlockedASR struct {
	liveFakeStreamer
	blocked <-chan struct{}
	entered chan struct{}
}

func (s *speakerBlockedASR) Open(ctx context.Context, req asr.StreamRequest) (asr.Stream, error) {
	base, err := s.liveFakeStreamer.Open(ctx, req)
	if err != nil {
		return nil, err
	}
	return &speakerBlockedStream{Stream: base, blocked: s.blocked, entered: s.entered}, nil
}

type speakerBlockedStream struct {
	asr.Stream
	blocked <-chan struct{}
	entered chan struct{}
}

func (s *speakerBlockedStream) Send(pcm []byte) error {
	select {
	case s.entered <- struct{}{}:
	default:
	}
	<-s.blocked
	return s.Stream.Send(pcm)
}

func TestLiveSpeakersFollowTheSharedSystemTrack(t *testing.T) {
	ctx := context.Background()
	m, _, _ := liveFixture(t, settings.MeetingTuning{})
	m.cfg.Dir = t.TempDir()
	ready := make(chan struct{})
	close(ready)
	system := &speakerTestCapture{input: make(chan []byte), stopped: make(chan struct{})}
	m.cfg.System = system
	m.cfg.Mic = &speakerTestCapture{stopped: make(chan struct{})}
	m.cfg.Settings = func() settings.Meeting { return settings.Meeting{LiveSpeakers: true} }
	m.cfg.SpeakerModel = &voiceTestModel{ready: ready}
	id, err := m.Start(ctx, StartRequest{Mode: ModeSubtitles})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Discard(ctx, id)
	if err := m.SetMode(ctx, id, ModeMeeting); err != nil {
		t.Fatal(err)
	}
	preview := make(chan struct{}, 1)
	m.Subscribe(func(s Snapshot) {
		if s.LiveSpeakers[SourceSystem] != "" {
			select {
			case preview <- struct{}{}:
			default:
			}
		}
	})
	select {
	case system.input <- make([]byte, asr.BytesPerSecond):
	case <-time.After(2 * time.Second):
		t.Fatal("the original system capture stopped")
	}
	select {
	case <-preview:
	case <-time.After(2 * time.Second):
		t.Fatal("switching from subtitles did not start live labels on the existing capture")
	}
	if err := m.SetMode(ctx, id, ModeSubtitles); err != nil {
		t.Fatal(err)
	}
	if s := m.Current(); len(s.LiveSpeakers) != 0 {
		t.Fatalf("speaker preview leaked into subtitles: %v", s.LiveSpeakers)
	}
}

func TestLiveSpeakerSettingChangesDuringCapture(t *testing.T) {
	ctx := context.Background()
	m, _, _ := liveFixture(t, settings.MeetingTuning{})
	m.cfg.Dir = t.TempDir()
	m.cfg.System = &speakerTestCapture{input: make(chan []byte), stopped: make(chan struct{})}
	m.cfg.Mic = &speakerTestCapture{stopped: make(chan struct{})}
	prefs := settings.Meeting{LiveSpeakers: true}
	m.cfg.Settings = func() settings.Meeting { return prefs }
	now := time.Unix(100, 0)
	m.cfg.Now = func() time.Time { return now }
	ready := make(chan struct{})
	close(ready)
	m.cfg.SpeakerModel = &voiceTestModel{ready: ready}
	id, err := m.Start(ctx, StartRequest{Mode: ModeMeeting})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Discard(ctx, id)
	tr := m.tracks[SourceSystem]
	run := tr.voice.Load()
	if run == nil {
		t.Fatal("capture started without the classifier")
	}
	frame := speaker.Frame{End: time.Second, Scores: [8]float32{.95}}
	m.observeVoiceFrames(id, []speaker.Frame{frame})
	if got := m.Current().LiveSpeakers[SourceSystem]; got != "~1" {
		t.Fatalf("initial preview = %q", got)
	}
	prefs.LiveSpeakers = false
	m.RefreshLiveSpeakers()
	frame.Start, frame.End = time.Second, 2*time.Second
	m.observeVoiceFrames(id, []speaker.Frame{frame})
	if tr.voice.Load() != nil || len(m.Current().LiveSpeakers) != 0 || m.acoustic.until != time.Second {
		t.Fatal("disabled labels still accept audio or in-flight results")
	}
	prefs.LiveSpeakers = true
	now = now.Add(3 * time.Second)
	m.RefreshLiveSpeakers()
	if tr.voice.Load() != run {
		t.Fatal("re-enabling replaced the classifier and its voice slots")
	}
	m.observeVoiceFrames(id, []speaker.Frame{frame})
	if m.acoustic.until != time.Second || len(m.Current().LiveSpeakers) != 0 {
		t.Fatal("an old callback crossed the disabled interval")
	}
	frame.Start, frame.End = 3*time.Second, 4*time.Second
	m.observeVoiceFrames(id, []speaker.Frame{frame})
	if m.Current().LiveSpeakers[SourceSystem] != "~1" {
		t.Fatal("new audio did not recover the original number")
	}
}

func TestCaptureFeedsSpeakersWhileASRSendIsBlocked(t *testing.T) {
	ctx := context.Background()
	db, err := sqlitestore.Open(ctx, filepath.Join(t.TempDir(), "db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	ready := make(chan struct{})
	close(ready)
	model := &voiceTestModel{ready: ready, entered: make(chan struct{}, 1)}
	blocked := make(chan struct{})
	var release sync.Once
	backend := &speakerBlockedASR{blocked: blocked, entered: make(chan struct{}, 1)}
	mic := &speakerTestCapture{stopped: make(chan struct{})}
	system := &speakerTestCapture{input: make(chan []byte, 2), stopped: make(chan struct{})}
	now := time.Unix(1700000000, 0)
	m := NewManager(Config{Mic: mic, System: system, Store: db.Meetings(), Dir: t.TempDir(), Now: func() time.Time { return now }, SpeakerModel: model, Settings: func() settings.Meeting { return settings.Meeting{LiveSpeakers: true} }, ASR: func(_ context.Context, src Source) (TrackASR, error) {
		var streamer asr.Streamer = &liveFakeStreamer{}
		if src == SourceSystem {
			streamer = backend
		}
		return TrackASR{Caps: streamer.Caps(), Streamer: streamer}, nil
	}})
	updated := make(chan struct{}, 1)
	m.Subscribe(func(s Snapshot) {
		if s.SpeakerAt >= 400*time.Millisecond {
			select {
			case updated <- struct{}{}:
			default:
			}
		}
	})
	id, err := m.Start(ctx, StartRequest{Mode: ModeMeeting})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { release.Do(func() { close(blocked) }); m.Discard(ctx, id) }()
	system.input <- make([]byte, 6400)
	select {
	case <-backend.entered:
	case <-time.After(5 * time.Second):
		t.Fatal("ASR did not receive its first packet")
	}
	system.input <- make([]byte, 6400)
	select {
	case <-updated:
	case <-time.After(5 * time.Second):
		t.Fatal("blocked ASR stopped acoustic speaker updates")
	}
}

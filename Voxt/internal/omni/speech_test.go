package omni

import (
	"bytes"
	"context"
	"encoding/base64"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni/omnitest"
)

// mossWithVAD is the fake's MOSS with Silero. It runs no Final in pauses
// (pause_final_test.go): the tests send their audio at once, and how much of
// it a pause's Final has would be chance.
func mossWithVAD(t *testing.T, opts omnitest.Opts) (*fake, *ASR) {
	t.Helper()
	f := newFake(t, opts, withServers(t, "moss_transcribe_diarize_server"))
	v, err := NewVAD(f.rt, f.model(VADSilero))
	if err != nil {
		t.Fatal(err)
	}
	a := f.asr(t, ASRMoss).WithVAD(v)
	a.spec.ASR.PauseFinal = 0
	return f, a
}

// TestMossSpeechOnly: MOSS's Final gets its speech with the long pause
// shortened, and no request for audio without speech.
func TestMossSpeechOnly(t *testing.T) {
	f, a := mossWithVAD(t, omnitest.Opts{})
	pcm := append(append(tone(time.Second, 0.3), silence(6*time.Second)...), tone(time.Second, 0.3)...)
	if _, err := a.Transcribe(context.Background(), asr.FileRequest{Audio: pcm, Format: "pcm", SampleRate: sampleRate}); err != nil {
		t.Fatal(err)
	}
	finals := f.records("final")
	if len(finals) != 1 || finals[0].Samples >= 4*sampleRate || finals[0].Samples < 2*sampleRate {
		t.Fatalf("finals %+v", finals)
	}
	res, err := a.Transcribe(context.Background(), asr.FileRequest{Audio: silence(5 * time.Second), Format: "pcm", SampleRate: sampleRate})
	if err != nil || res.Text != "" || len(f.records("final")) != 1 {
		t.Fatalf("silence: %q, %v, finals %+v", res.Text, err, f.records("final"))
	}
}

// TestMossLivePauses: MOSS's realtime socket does not get a long pause,
// though the preview's coverage is the whole recording; the Final still
// gets all the audio to look at.
func TestMossLivePauses(t *testing.T) {
	f, a := mossWithVAD(t, omnitest.Opts{})
	st, err := a.Open(context.Background(), asr.StreamRequest{SampleRate: sampleRate})
	if err != nil {
		t.Fatal(err)
	}
	pcm := append(append(tone(time.Second, 0.3), silence(6*time.Second)...), tone(time.Second, 0.3)...)
	sendAll(t, st, pcm)
	s := st.(*live)
	waitIdle(t, s)
	if err := st.Finish(); err != nil {
		t.Fatal(err)
	}
	drain(t, st)
	f.waitLogged(t, "live session ended") // the fake's record is written first
	live := f.records("live")
	if len(live) != 1 {
		t.Fatalf("live records %+v", live)
	}
	if got := live[0].Samples; got >= 4*sampleRate || got < 2*sampleRate {
		t.Errorf("the socket got %d samples of %d", got, len(pcm)/2)
	}
	s.mu.Lock()
	previewed := s.previewed
	s.mu.Unlock()
	if previewed < len(pcm)-sampleRate*2 {
		t.Errorf("the preview covers %d bytes of %d", previewed, len(pcm))
	}
	if finals := f.records("final"); len(finals) != 1 || finals[0].Samples < 2*sampleRate || finals[0].Samples >= 4*sampleRate {
		t.Errorf("finals %+v", finals)
	}
}

// TestMossPrefillsFirstWindow: with more than 30 s of speech, MOSS's server
// gets the first 30 s while the recording runs, to prefill, and the Final's
// audio begins with exactly them, though only a later pause makes cutting the
// silence at the start worth it.
func TestMossPrefillsFirstWindow(t *testing.T) {
	f, a := mossWithVAD(t, omnitest.Opts{RecordAudio: true})
	st, err := a.Open(context.Background(), asr.StreamRequest{SampleRate: sampleRate})
	if err != nil {
		t.Fatal(err)
	}
	sendAll(t, st, append(silence(700*time.Millisecond), tone(31*time.Second, 0.3)...))
	f.waitLogged(t, "the first window of the recording")
	sendAll(t, st, append(silence(3*time.Second), tone(2*time.Second, 0.3)...))
	if err := st.Finish(); err != nil {
		t.Fatal(err)
	}
	drain(t, st)
	finals := f.records("final")
	if len(finals) != 2 || finals[0].Fields["prefill_only"] != "true" || finals[1].Fields["prefill_only"] != "" {
		t.Fatalf("%d finals, want the window and the Final", len(finals))
	}
	window, _ := base64.StdEncoding.DecodeString(finals[0].Audio)
	final, _ := base64.StdEncoding.DecodeString(finals[1].Audio)
	if len(window) != 30*sampleRate*2 || !bytes.HasPrefix(final, window) {
		t.Errorf("a window of %d bytes, with which the Final's %d do not begin", len(window), len(final))
	}
}

// TestSalvageAfterPauseCut: the socket never hears the pauses the cut
// drops, but Salvage still weighs the pieces' coverage against the whole
// recording: speech, a long pause and more speech, with the Final
// failing, salvages the preview's text (it carries every stretch), not
// only the early pieces'.
func TestSalvageAfterPauseCut(t *testing.T) {
	f, a := mossWithVAD(t, omnitest.Opts{Text: "p{n}", FailFrom: 2})
	a.spec.ASR.PiecesAfter, a.spec.ASR.PieceMin, a.spec.ASR.PieceSeconds, a.spec.ASR.PieceMax = 2*time.Second, time.Second, 1500*time.Millisecond, 3*time.Second
	a.spec.ASR.PauseMin = 150 * time.Millisecond
	st, err := a.Open(context.Background(), asr.StreamRequest{SampleRate: sampleRate})
	if err != nil {
		t.Fatal(err)
	}
	pcm := append(append(tone(500*time.Millisecond, 0.3), silence(10*time.Second)...), tone(500*time.Millisecond, 0.3)...)
	sendAll(t, st, pcm)
	select { // the preview heard the speech
	case ev := <-st.Events():
		if ev.Kind != asr.EventPartial {
			t.Fatalf("before Finish: %+v", ev)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("no live partial")
	}
	f.waitLogged(t, "piece 1 of the recording")
	waitIdle(t, st.(*live)) // the second stretch reached the socket
	if err := st.Finish(); err != nil {
		t.Fatal(err)
	}
	evs := drain(t, st)
	if last := evs[len(evs)-1]; last.Kind != asr.EventError {
		t.Fatalf("last %+v", last)
	}
	if got := st.(asr.Salvager).Salvage(); !strings.HasPrefix(got, "partial") {
		t.Errorf("salvaged %q, want the preview's text, which carries every stretch of speech", got)
	}
}

// TestSalvageDrainsQueuedTail: speech still queued for the socket when
// Stop comes is delivered after the Final fails, before Salvage, so a
// failed Final salvages the tail's words too. Speech, a long pause and
// more speech; the writer is held, so the stretch after the pause is
// provably still queued at Stop, and its text differs from the stretch
// before it.
func TestSalvageDrainsQueuedTail(t *testing.T) {
	f, a := mossWithVAD(t, omnitest.Opts{Text: "p{n}", FailFrom: 2, Delay: 2 * time.Second})
	a.spec.ASR.PiecesAfter, a.spec.ASR.PieceMin, a.spec.ASR.PieceSeconds, a.spec.ASR.PieceMax = 2*time.Second, time.Second, 1500*time.Millisecond, 3*time.Second
	a.spec.ASR.PauseMin = 150 * time.Millisecond
	st, err := a.Open(context.Background(), asr.StreamRequest{SampleRate: sampleRate})
	if err != nil {
		t.Fatal(err)
	}
	s := st.(*live)
	queued := func() int {
		s.mu.Lock()
		defer s.mu.Unlock()
		return s.queued
	}
	// The stretch before the pause reaches the server.
	sendAll(t, st, tone(500*time.Millisecond, 0.3))
	var before string
	select {
	case ev := <-st.Events():
		if ev.Kind != asr.EventPartial {
			t.Fatalf("before the pause: %+v", ev)
		}
		before = ev.Text
	case <-time.After(10 * time.Second):
		t.Fatal("no live partial")
	}
	waitIdle(t, s) // the writer is idle before it is held
	// Hold the writer: the stretch after the pause is still queued at Stop.
	gate := make(chan struct{})
	s.writeGate = gate
	sendAll(t, st, silence(10*time.Second))
	f.waitLogged(t, "piece 1 of the recording") // the first Final of two
	sendAll(t, st, tone(500*time.Millisecond, 0.3))
	if queued() == 0 {
		t.Fatal("the tail was not queued for the socket")
	}
	if err := st.Finish(); err != nil {
		t.Fatal(err)
	}
	close(gate)
	// The Final fails; the drain then delivers the tail, and its
	// (different) text joins the preview before Salvage proves it.
	evs := drain(t, st)
	if last := evs[len(evs)-1]; last.Kind != asr.EventError {
		t.Fatalf("last %+v", last)
	}
	if got := st.(asr.Salvager).Salvage(); !strings.HasPrefix(got, "partial ") || got == before {
		t.Errorf("salvaged %q, want the preview's text with the stretch after the pause (before it %q)", got, before)
	}
}

// TestSalvageAwaitsTailRecognition: the Final can fail (in 50 ms here)
// before the server recognized the tail it already accepted — the
// partial after the pause lags 2 s behind. Salvage still has the tail's
// words: the stream wraps the live session up (transcription.done) and
// waits for the server's answer before it ends.
func TestSalvageAwaitsTailRecognition(t *testing.T) {
	f, a := mossWithVAD(t, omnitest.Opts{Text: "p{n}", FailFrom: 2, LiveSegDelay: 2 * time.Second})
	a.spec.ASR.PiecesAfter, a.spec.ASR.PieceMin, a.spec.ASR.PieceSeconds, a.spec.ASR.PieceMax = 2*time.Second, time.Second, 1500*time.Millisecond, 3*time.Second
	a.spec.ASR.PauseMin = 150 * time.Millisecond
	st, err := a.Open(context.Background(), asr.StreamRequest{SampleRate: sampleRate})
	if err != nil {
		t.Fatal(err)
	}
	sendAll(t, st, tone(500*time.Millisecond, 0.3))
	var before string
	select {
	case ev := <-st.Events():
		if ev.Kind != asr.EventPartial {
			t.Fatalf("before the pause: %+v", ev)
		}
		before = ev.Text
	case <-time.After(10 * time.Second):
		t.Fatal("no live partial")
	}
	sendAll(t, st, silence(10*time.Second))
	f.waitLogged(t, "piece 1 of the recording") // the first Final of two
	sendAll(t, st, tone(500*time.Millisecond, 0.3))
	if err := st.Finish(); err != nil {
		t.Fatal(err)
	}
	evs := drain(t, st)
	if last := evs[len(evs)-1]; last.Kind != asr.EventError {
		t.Fatalf("last %+v", last)
	}
	if got := st.(asr.Salvager).Salvage(); !strings.HasPrefix(got, "partial ") || got == before {
		t.Errorf("salvaged %q, want the preview's text with the stretch after the pause (before it %q)", got, before)
	}
}

// TestLiveFinalDoesNotWaitForThePreview: the wrap-up (draining the
// preview's queue and awaiting the server's recognition of it) is for
// Salvage, so a succeeding Final does not wait for it. The realtime
// partial after the first lags 2 s behind; Stop comes with it lagging,
// and the Final's result still arrives well inside the lag.
func TestLiveFinalDoesNotWaitForThePreview(t *testing.T) {
	f, a := mossWithVAD(t, omnitest.Opts{Text: "p{n}", LiveSegDelay: 2 * time.Second})
	st, err := a.Open(context.Background(), asr.StreamRequest{SampleRate: sampleRate})
	if err != nil {
		t.Fatal(err)
	}
	// Two stretches of speech: the second one's partial lags 2 s behind.
	// The append that triggers it precedes any wrap-up on the socket, so
	// a wrap-up would always land behind the lag.
	sendAll(t, st, tone(1500*time.Millisecond, 0.3))
	select {
	case ev := <-st.Events():
		if ev.Kind != asr.EventPartial {
			t.Fatalf("before the second stretch: %+v", ev)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("no live partial")
	}
	sendAll(t, st, tone(1500*time.Millisecond, 0.3))
	stopped := time.Now()
	if err := st.Finish(); err != nil {
		t.Fatal(err)
	}
	evs := drain(t, st)
	if took := time.Since(stopped); took > 2*time.Second {
		t.Errorf("the Final's result came %v after Stop: it waited for the lagging partial", took)
	}
	if last := evs[len(evs)-1]; last.Kind != asr.EventFinal || last.Text != "p1" {
		t.Fatalf("last %+v", last)
	}
	if finals := f.records("final"); len(finals) != 1 || finals[0].Samples != 3*sampleRate {
		t.Errorf("finals %+v", finals)
	}
}

// TestSalvageDuringASlowFinal: Salvage is also the fallback when the
// Final takes too long (the session's recognition limit fires with the
// Final still running). The wrap-up runs then too, so the tail whose
// partial lags (2 s here) joins the preview Salvage reads; the slow
// Final (5 s) still ends the stream with its own result afterwards.
func TestSalvageDuringASlowFinal(t *testing.T) {
	_, a := mossWithVAD(t, omnitest.Opts{Text: "p{n}", Delay: 5 * time.Second, LiveSegDelay: 2 * time.Second})
	st, err := a.Open(context.Background(), asr.StreamRequest{SampleRate: sampleRate})
	if err != nil {
		t.Fatal(err)
	}
	sendAll(t, st, tone(500*time.Millisecond, 0.3))
	var before string
	select {
	case ev := <-st.Events():
		if ev.Kind != asr.EventPartial {
			t.Fatalf("before the pause: %+v", ev)
		}
		before = ev.Text
	case <-time.After(10 * time.Second):
		t.Fatal("no live partial")
	}
	sendAll(t, st, silence(10*time.Second))
	sendAll(t, st, tone(500*time.Millisecond, 0.3))
	if err := st.Finish(); err != nil {
		t.Fatal(err)
	}
	// The Final is still running (5 s): Salvage is the timeout fallback,
	// and it must carry the tail whose partial lags 2 s.
	if got := st.(asr.Salvager).Salvage(); !strings.HasPrefix(got, "partial ") || got == before {
		t.Errorf("salvaged %q, want the preview's text with the stretch after the pause (before it %q)", got, before)
	}
	evs := drain(t, st)
	if last := evs[len(evs)-1]; last.Kind != asr.EventFinal || last.Text != "p1" {
		t.Fatalf("last %+v", last)
	}
}

// TestSalvageAwaitsTailRecognitionQuiet: the same tail-recognition
// case, but the server has said nothing for longer than previewQuiet
// when the wrap-up starts — a real pause keeps it that silent with
// everything fine. The quiet window starts at the wrap-up's
// transcription.done, so the lagging tail's recognition is still
// awaited. lastRecv is backdated, not slept: deterministic.
func TestSalvageAwaitsTailRecognitionQuiet(t *testing.T) {
	f, a := mossWithVAD(t, omnitest.Opts{Text: "p{n}", FailFrom: 2, LiveSegDelay: 2 * time.Second})
	a.spec.ASR.PiecesAfter, a.spec.ASR.PieceMin, a.spec.ASR.PieceSeconds, a.spec.ASR.PieceMax = 2*time.Second, time.Second, 1500*time.Millisecond, 3*time.Second
	a.spec.ASR.PauseMin = 150 * time.Millisecond
	st, err := a.Open(context.Background(), asr.StreamRequest{SampleRate: sampleRate})
	if err != nil {
		t.Fatal(err)
	}
	sendAll(t, st, tone(500*time.Millisecond, 0.3))
	var before string
	select {
	case ev := <-st.Events():
		if ev.Kind != asr.EventPartial {
			t.Fatalf("before the pause: %+v", ev)
		}
		before = ev.Text
	case <-time.After(10 * time.Second):
		t.Fatal("no live partial")
	}
	sendAll(t, st, silence(10*time.Second))
	f.waitLogged(t, "piece 1 of the recording") // the first Final of two
	sendAll(t, st, tone(500*time.Millisecond, 0.3))
	s := st.(*live)
	s.mu.Lock()
	s.lastRecv = time.Now().Add(-2 * previewQuiet) // a long pause with no server word
	s.mu.Unlock()
	if err := st.Finish(); err != nil {
		t.Fatal(err)
	}
	evs := drain(t, st)
	if last := evs[len(evs)-1]; last.Kind != asr.EventError {
		t.Fatalf("last %+v", last)
	}
	if got := st.(asr.Salvager).Salvage(); !strings.HasPrefix(got, "partial ") || got == before {
		t.Errorf("salvaged %q, want the preview's text with the stretch after the pause (before it %q)", got, before)
	}
}

// TestSalvageQuietWindowRestartsOnServerMessages: recognition can take
// longer than previewQuiet in total. Each new server message restarts the
// quiet window, so a later partial is not abandoned between messages.
func TestSalvageQuietWindowRestartsOnServerMessages(t *testing.T) {
	_, a := mossWithVAD(t, omnitest.Opts{Text: "p{n}", FailFrom: 1, LiveSegDelay: 2 * time.Second})
	st, err := a.Open(context.Background(), asr.StreamRequest{SampleRate: sampleRate})
	if err != nil {
		t.Fatal(err)
	}
	sendAll(t, st, tone(4*time.Second, 0.3))
	if err := st.Finish(); err != nil {
		t.Fatal(err)
	}
	evs := drain(t, st)
	if last := evs[len(evs)-1]; last.Kind != asr.EventError {
		t.Fatalf("last %+v", last)
	}
	if got := st.(asr.Salvager).Salvage(); !strings.Contains(got, "partial 31") {
		t.Errorf("salvaged %q, want the partial recognised after several quiet windows", got)
	}
}

func TestMossDiarizeNoSpeech(t *testing.T) {
	f, a := mossWithVAD(t, omnitest.Opts{Segments: true})
	res, err := a.Diarize(context.Background(), asr.FileRequest{Audio: silence(5 * time.Second), Format: "pcm", SampleRate: sampleRate})
	if err != nil || res.Text != "" || len(res.Segments) != 0 || len(f.records("final")) != 0 {
		t.Fatalf("%+v, %v, finals %+v", res, err, f.records("final"))
	}
}

// TestMossDiarizeTags: the overall text and every speaker segment come
// without MOSS's timestamp and speaker tags.
func TestMossDiarizeTags(t *testing.T) {
	f := newFake(t, omnitest.Opts{Text: "[0.25][S01]hello there[1.50]", Segments: true, SegmentTags: true}, withServers(t, "moss_transcribe_diarize_server"))
	res, err := f.asr(t, ASRMoss).Diarize(context.Background(), asr.FileRequest{Audio: tone(time.Second, 0.3), Format: "pcm", SampleRate: sampleRate})
	if err != nil || res.Text != "hello there" {
		t.Fatalf("%q, %v", res.Text, err)
	}
	if len(res.Segments) != 2 || res.Segments[0].Text != "first" || res.Segments[1].Text != "second" {
		t.Errorf("segments %+v", res.Segments)
	}
}

// TestPauseCut: speech passes with its pre-roll; a pause passes only its
// first GapKeepMS/2.
func TestPauseCut(t *testing.T) {
	c := newPauseCut()
	sent := 0
	push := func(pcm []byte) {
		for _, fr := range asr.Frames(pcm, 100*time.Millisecond, sampleRate) {
			out, _ := c.push(fr)
			sent += len(out)
		}
	}
	push(silence(2 * time.Second))
	if sent != 0 {
		t.Fatalf("leading silence: %d bytes", sent)
	}
	push(tone(time.Second, 0.3))
	if second := sampleRate * 2; sent < second || sent > second*3/2 {
		t.Fatalf("speech: %d bytes", sent)
	}
	before := sent
	push(silence(5 * time.Second))
	if pause := sent - before; pause == 0 || pause > sampleRate*2 {
		t.Fatalf("pause: %d bytes", pause)
	}
}

// TestPauseCutLargeChunk: a slow model can deliver speech and the pause
// after it in one Send. The speech before that pause must still pass.
func TestPauseCutLargeChunk(t *testing.T) {
	c := newPauseCut()
	pcm := append(tone(time.Second, 0.3), silence(6*time.Second)...)
	out, _ := c.push(pcm)
	if speech := len(tone(time.Second, 0.3)); len(out) < speech {
		t.Fatalf("only %d of at least %d speech bytes passed", len(out), speech)
	}
}

func whisperWithVAD(t *testing.T, opts omnitest.Opts) (*fake, *ASR) {
	t.Helper()
	f := newFake(t, opts, withServers(t, "whisper_server"))
	v, err := NewVAD(f.rt, f.model(VADSilero))
	if err != nil {
		t.Fatal(err)
	}
	return f, f.asr(t, ASRWhisperTurbo).WithVAD(v)
}

// #4683: Whisper with Silero drops silence and non-speech noise in single-chunk
// Finals, batched multi-chunk Finals, and live batch previews while keeping
// speech and compacting long silent pauses.
func TestWhisperSpeechOnlyAndPreview(t *testing.T) {
	t.Run("single chunk silence and pause compaction", func(t *testing.T) {
		f, a := whisperWithVAD(t, omnitest.Opts{Text: "spoken"})
		res, err := a.Transcribe(context.Background(), asr.FileRequest{Audio: silence(5 * time.Second), Format: "pcm", SampleRate: sampleRate})
		if err != nil || res.Text != "" || len(f.records("final")) != 0 {
			t.Fatalf("silence: %q, %v, finals %+v", res.Text, err, f.records("final"))
		}
		pcm := append(append(tone(time.Second, 0.3), silence(6*time.Second)...), tone(time.Second, 0.3)...)
		res, err = a.Transcribe(context.Background(), asr.FileRequest{Audio: pcm, Format: "pcm", SampleRate: sampleRate})
		if err != nil || res.Text != "spoken" {
			t.Fatalf("speech with pause: %q, %v", res.Text, err)
		}
		finals := f.records("final")
		if len(finals) != 1 || finals[0].Samples >= 4*sampleRate || finals[0].Samples < 2*sampleRate {
			t.Fatalf("finals %+v", finals)
		}
	})

	t.Run("batched chunks drop silent chunks before packing", func(t *testing.T) {
		f, a := whisperWithVAD(t, omnitest.Opts{Text: "chunk", WindowTexts: []string{"first", "second"}})
		// 20 s speech + 40 s silence + 10 s speech -> 3 chunks, middle chunk has no speech.
		pcm := append(tone(20*time.Second, 0.3), silence(40*time.Second)...)
		pcm = append(pcm, tone(10*time.Second, 0.3)...)
		res, err := a.Transcribe(context.Background(), asr.FileRequest{Audio: pcm, Format: "pcm", SampleRate: sampleRate})
		if err != nil {
			t.Fatal(err)
		}
		finals := f.records("final")
		if len(finals) != 1 || finals[0].Samples != 2*30*sampleRate || res.Text != "first second" {
			t.Fatalf("batched result %q, finals %+v (want 2 speech windows, not 3)", res.Text, finals)
		}
	})

	t.Run("batch preview skips silence and keeps speech", func(t *testing.T) {
		f, a := whisperWithVAD(t, omnitest.Opts{Text: "hello"})
		st, err := a.Open(context.Background(), asr.StreamRequest{SampleRate: sampleRate})
		if err != nil {
			t.Fatal(err)
		}
		sendAll(t, st, silence(2500*time.Millisecond))
		if err := st.Finish(); err != nil {
			t.Fatal(err)
		}
		evs := drain(t, st)
		if last := evs[len(evs)-1]; last.Kind != asr.EventFinal || last.Text != "" {
			t.Fatalf("silent stream events %+v", evs)
		}
		if finals := f.records("final"); len(finals) != 0 {
			t.Fatalf("silent Whisper stream sent %d requests: %+v", len(finals), finals)
		}

		st2, err := a.Open(context.Background(), asr.StreamRequest{SampleRate: sampleRate})
		if err != nil {
			t.Fatal(err)
		}
		sendAll(t, st2, tone(2500*time.Millisecond, 0.3))
		select {
		case ev := <-st2.Events():
			if ev.Kind != asr.EventPartial || ev.Text != "hello" {
				t.Fatalf("preview %+v", ev)
			}
		case <-time.After(10 * time.Second):
			t.Fatal("no preview for speech")
		}
		if err := st2.Finish(); err != nil {
			t.Fatal(err)
		}
		evs2 := drain(t, st2)
		if last := evs2[len(evs2)-1]; last.Kind != asr.EventFinal || last.Text != "hello" {
			t.Fatalf("speech stream events %+v", evs2)
		}
	})

	t.Run("batch preview filters retained audio after PCM compaction", func(t *testing.T) {
		_, a := whisperWithVAD(t, omnitest.Opts{})
		preview := previewVAD{a: a}
		defer preview.close()
		ctx := context.Background()
		speech := tone(time.Second, 0.3)
		if filtered, ok := preview.filter(ctx, speech, 0, 0); !ok || len(filtered) == 0 {
			t.Fatal("no speech in the initial preview")
		}

		// A piece can compact past the last byte fed to the VAD between preview ticks.
		audioStart := len(speech) + 2
		if filtered, ok := preview.filter(ctx, speech, audioStart, audioStart); !ok || len(filtered) == 0 {
			t.Fatal("no speech in the preview after a compacted gap")
		}
		audioStart += len(speech)
		if filtered, ok := preview.filter(ctx, silence(time.Second), audioStart, audioStart); ok || len(filtered) != 0 {
			t.Fatal("speech from the completed piece leaked into the silent preview")
		}
	})

	t.Run("KeepSilence bypasses Whisper gate but keeps MOSS gate", func(t *testing.T) {
		f, a := whisperWithVAD(t, omnitest.Opts{Text: "raw"})
		res, err := a.Transcribe(context.Background(), asr.FileRequest{
			Audio: silence(2 * time.Second), Format: "pcm", SampleRate: sampleRate, KeepSilence: true,
		})
		if err != nil || res.Text != "raw" || len(f.records("final")) != 1 {
			t.Fatalf("KeepSilence whisper transcribe: %q, %v, finals %+v", res.Text, err, f.records("final"))
		}
		st, err := a.Open(context.Background(), asr.StreamRequest{SampleRate: sampleRate, KeepSilence: true})
		if err != nil {
			t.Fatal(err)
		}
		sendAll(t, st, silence(2*time.Second))
		if err := st.Finish(); err != nil {
			t.Fatal(err)
		}
		evs := drain(t, st)
		if last := evs[len(evs)-1]; last.Kind != asr.EventFinal || last.Text != "raw" {
			t.Fatalf("KeepSilence whisper stream events %+v", evs)
		}

		mf, ma := mossWithVAD(t, omnitest.Opts{Text: "never"})
		mres, err := ma.Transcribe(context.Background(), asr.FileRequest{
			Audio: silence(2 * time.Second), Format: "pcm", SampleRate: sampleRate, KeepSilence: true,
		})
		if err != nil || mres.Text != "" || len(mf.records("final")) != 0 {
			t.Fatalf("KeepSilence MOSS transcribe bypassed gate: %q, %v, finals %+v", mres.Text, err, mf.records("final"))
		}
		dres, err := ma.Diarize(context.Background(), asr.FileRequest{
			Audio: silence(2 * time.Second), Format: "pcm", SampleRate: sampleRate, KeepSilence: true,
		})
		if err != nil || dres.Text != "" || len(mf.records("final")) != 0 {
			t.Fatalf("KeepSilence MOSS diarize bypassed gate: %q, %v, finals %+v", dres.Text, err, mf.records("final"))
		}
		mst, err := ma.Open(context.Background(), asr.StreamRequest{SampleRate: sampleRate, KeepSilence: true})
		if err != nil {
			t.Fatal(err)
		}
		ms := mst.(*live)
		if ms.cut == nil {
			t.Fatal("KeepSilence disabled MOSS pauseCut")
		}
		sendAll(t, mst, silence(2*time.Second))
		waitIdle(t, ms)
		if err := mst.Finish(); err != nil {
			t.Fatal(err)
		}
		mevs := drain(t, mst)
		if last := mevs[len(mevs)-1]; last.Kind != asr.EventFinal || last.Text != "" {
			t.Fatalf("KeepSilence MOSS stream bypassed gate: %+v", mevs)
		}
		mf.waitLogged(t, "live session ended")
		for _, rec := range mf.records("live") {
			if rec.Samples != 0 {
				t.Fatalf("KeepSilence MOSS live socket received silence: %+v", rec)
			}
		}
	})
}

func TestSpeechSegmentsFromChunks(t *testing.T) {
	vt := VADTuning{MinSpeech: 250 * time.Millisecond, MinSilence: 100 * time.Millisecond, SpeechPad: 30 * time.Millisecond, Chunk: 512}
	// 120 chunks (~3.84 s): short 2-chunk blip (64 ms < MinSpeech), then
	// 12-chunk speech + 2-chunk gap (64 ms < MinSilence) + 12-chunk speech,
	// then 20-chunk pause (640 ms) + 12-chunk speech.
	speech := make([]bool, 120)
	for i := 2; i < 4; i++ {
		speech[i] = true
	}
	for i := 20; i < 32; i++ {
		speech[i] = true
	}
	for i := 34; i < 46; i++ {
		speech[i] = true
	}
	for i := 66; i < 78; i++ {
		speech[i] = true
	}
	segs := speechSegmentsFromChunks(speech, 512, 0, 120*512, vt)
	if len(segs) != 2 {
		t.Fatalf("want 2 segments (blip dropped, short gap merged), got %+v", segs)
	}
	// Tail starting at chunk 50 sees only the second speech segment in tail-relative samples.
	tailSegs := speechSegmentsFromChunks(speech, 512, 50*512, 120*512, vt)
	if len(tailSegs) != 1 || tailSegs[0].Start >= 16*512 || tailSegs[0].End <= 28*512 {
		t.Fatalf("tail segments = %+v", tailSegs)
	}
}

type fakePauseVAD struct {
	prob   float64
	closes int
}

func (f *fakePauseVAD) Feed([]byte) ([]float64, error) { return []float64{f.prob}, nil }
func (f *fakePauseVAD) Chunk() int                     { return 512 }
func (f *fakePauseVAD) Threshold() float64             { return 0.5 }
func (f *fakePauseVAD) Close()                         { f.closes++ }

// #4683: pauseCut uses Silero probabilities so loud non-speech noise is kept
// off MOSS's realtime socket while quiet speech still passes.
func TestPauseCutUsesSileroModel(t *testing.T) {
	ms := &fakePauseVAD{prob: 0.05}
	c := newPauseCutWithModel(ms)
	// Loud noise that energy VAD would treat as speech, but Silero rejects.
	if out, _ := c.push(tone(2*time.Second, 0.3)); len(out) != 0 {
		t.Fatalf("non-speech noise passed %d bytes", len(out))
	}
	// Very quiet speech (-50 dBFS) that Silero recognises as speech.
	ms.prob = 0.9
	quietSpeech := tone(time.Second, 0.004)
	if out, _ := c.push(quietSpeech); len(out) < len(quietSpeech) {
		t.Fatalf("quiet speech passed %d bytes, want at least %d", len(out), len(quietSpeech))
	}
	c.close()
	c.close()
	if ms.closes != 1 {
		t.Fatalf("closes = %d, want 1", ms.closes)
	}
}

package omni

import (
	"bytes"
	"context"
	"encoding/base64"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni/omnitest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

// qwenWithVAD is the fake's Qwen3-ASR with Silero.
func qwenWithVAD(t *testing.T, f *fake) *ASR {
	t.Helper()
	v, err := NewVAD(f.rt, f.model(VADSilero))
	if err != nil {
		t.Fatal(err)
	}
	return f.asr(t, ASRAccurate).WithVAD(v)
}

// spoken says whether a recorded Final request's audio has a tone, which
// the fake's voice activity server takes for speech.
func spoken(t *testing.T, r omnitest.Record) bool {
	t.Helper()
	pcm, err := base64.StdEncoding.DecodeString(r.Audio)
	if err != nil {
		t.Fatal(err)
	}
	return len(bytes.Trim(pcm, "\x00")) > 0
}

// TestSpeechFreeParts: told the language, Qwen3-ASR writes its context, or
// words of its own, for audio without speech (#5224). The parts of a
// recording that have none are not recognised: the tail the pieces leave,
// a chunk of a long file, a whole recording. A piece of a live session is
// still sent, for one token whose text is not kept, since the session
// moves its Final's start with it.
func TestSpeechFreeParts(t *testing.T) {
	ctx := context.Background()
	const prompt = "The speaker works on VoxtNew."
	stream := asr.StreamRequest{SampleRate: sampleRate, Lang: "zh", Prompt: prompt, Hints: []string{"VoxtNew"}}
	file := func(pcm []byte) asr.FileRequest {
		return asr.FileRequest{Audio: pcm, Format: "pcm", SampleRate: sampleRate, Lang: "zh", Prompt: prompt, Hints: []string{"VoxtNew"}}
	}
	final := func(t *testing.T, st asr.Stream) asr.Event {
		t.Helper()
		if err := st.Finish(); err != nil {
			t.Fatal(err)
		}
		evs := drain(t, st)
		if last := evs[len(evs)-1]; last.Kind == asr.EventFinal {
			return last
		}
		t.Fatalf("events %+v", evs)
		return asr.Event{}
	}

	t.Run("the tail after the pieces", func(t *testing.T) {
		f := newFake(t, omnitest.Opts{Text: "p{n}", RecordAudio: true}, nil)
		st, err := piecesASR(t, f).Open(ctx, stream)
		if err != nil {
			t.Fatal(err)
		}
		sendAll(t, st, speechAndPauses(2))
		f.waitLogged(t, "piece 1 of the recording")
		// The second piece ends in this pause, 2.2 s before the recording does.
		sendAll(t, st, silence(2500*time.Millisecond))
		f.waitLogged(t, "piece 2 of the recording")
		if last := final(t, st); last.Text != "p1 p2" {
			t.Errorf("final %q, want the two pieces' text", last.Text)
		}
		finals := f.records("final")
		if len(finals) != 2 || !spoken(t, finals[0]) || !spoken(t, finals[1]) {
			t.Errorf("%d Final requests, want the two pieces and none for the tail without speech", len(finals))
		}
	})

	t.Run("a piece of a live session", func(t *testing.T) {
		f := newFake(t, omnitest.Opts{Text: "p{n}", RecordAudio: true}, nil)
		st, err := piecesASR(t, f).Open(ctx, stream)
		if err != nil {
			t.Fatal(err)
		}
		sendAll(t, st, speechAndPauses(2))
		f.waitLogged(t, "piece 1 of the recording")
		// The second piece ends in this pause, and the third is all pause.
		sendAll(t, st, silence(8*time.Second))
		f.waitLogged(t, "piece 3 of the recording")
		sendAll(t, st, tone(1200*time.Millisecond, 0.3))
		last := final(t, st)
		var want []string
		at, quiet := 0, 0
		for i, r := range f.records("final") {
			piece := r.Fields["realtime_piece_end"] != ""
			if piece {
				at += r.Samples
				if r.Fields["realtime_piece_end"] != strconv.Itoa(at) {
					t.Errorf("request %d ends at %s, want %d: the session is told where every piece ends", i+1, r.Fields["realtime_piece_end"], at)
				}
			}
			if spoken(t, r) {
				want = append(want, "p"+strconv.Itoa(i+1))
				continue
			}
			quiet++
			if !piece || r.Fields["max_new_tokens"] != "1" {
				t.Errorf("request %d has no speech: %+v, want only a piece of the session, for one token", i+1, r.Fields)
			}
		}
		if quiet == 0 {
			t.Fatal("no piece without speech was cut")
		}
		if last.Text != strings.Join(want, " ") {
			t.Errorf("final %q, want %q: the text of the requests with speech", last.Text, strings.Join(want, " "))
		}
	})

	t.Run("a chunk of a long file", func(t *testing.T) {
		f := newFake(t, omnitest.Opts{Text: "p{n}", RecordAudio: true}, nil)
		a := qwenWithVAD(t, f)
		req := file(append(tone(58*time.Second, 0.3), silence(10*time.Second)...))
		res, err := a.Transcribe(ctx, req)
		if finals := f.records("final"); err != nil || res.Text != "p1" || len(finals) != 1 || !spoken(t, finals[0]) {
			t.Fatalf("%q, %v, %d Final requests, want one for the chunk with speech", res.Text, err, len(finals))
		}
		// A caller that keeps silence gets both chunks recognised.
		req.KeepSilence = true
		res, err = a.Transcribe(ctx, req)
		if finals := f.records("final"); err != nil || res.Text != "p2 p3" || len(finals) != 3 {
			t.Errorf("keeping silence: %q, %v, %d Final requests in all, want two more", res.Text, err, len(finals))
		}
	})

	t.Run("a whole recording", func(t *testing.T) {
		f := newFake(t, omnitest.Opts{Text: "p{n}"}, nil)
		a := qwenWithVAD(t, f)
		res, err := a.Transcribe(ctx, file(silence(2*time.Second)))
		if err != nil || res.Text != "" || len(f.records("final")) != 0 {
			t.Fatalf("%q, %v, %d Final requests, want none", res.Text, err, len(f.records("final")))
		}
		// Silero is asked with the lower threshold of this question, and no shortest speech.
		if asked := f.records("vad-timestamps"); len(asked) != 1 || asked[0].Fields["threshold"] != "0.2" || asked[0].Fields["min_speech_duration_ms"] != "0" {
			t.Errorf("voice activity requests %+v", asked)
		}
		// A live recording the preview wrote nothing for.
		st, err := a.Open(ctx, stream)
		if err != nil {
			t.Fatal(err)
		}
		sendAll(t, st, silence(50*time.Millisecond))
		if last := final(t, st); last.Text != "" || len(f.records("final")) != 0 {
			t.Errorf("live: %q, %d Final requests, want none", last.Text, len(f.records("final")))
		}
	})

	t.Run("a word shorter than the detector's shortest speech", func(t *testing.T) {
		f := newFake(t, omnitest.Opts{Text: "p{n}"}, nil)
		a := qwenWithVAD(t, f)
		word := slices.Concat(silence(time.Second), tone(150*time.Millisecond, 0.3), silence(2*time.Second))
		if segs, err := a.vad.Speech(ctx, word, sampleRate); err != nil || len(segs) != 0 {
			t.Fatalf("the detector's own tuning: %v, %v, want no speech (MinSpeech)", segs, err)
		}
		if res, err := a.Transcribe(ctx, file(word)); err != nil || res.Text != "p1" || len(f.records("final")) != 1 {
			t.Errorf("%q, %v, %d Final requests, want the word recognised", res.Text, err, len(f.records("final")))
		}
	})

	t.Run("when Silero does not answer", func(t *testing.T) {
		gate := newPieceTestGate(t)
		f := newFake(t, omnitest.Opts{Text: "p{n}", GateURL: gate.server.URL}, nil)
		a := qwenWithVAD(t, f)
		type result struct {
			text string
			err  error
		}
		done := make(chan result, 1)
		go func() {
			res, err := a.Transcribe(ctx, file(silence(2*time.Second)))
			done <- result{res.Text, err}
		}()
		// The voice activity request is never answered: once vad.ModelTimeout
		// is over, the recording is recognised as before.
		if held := gate.next(t); held.eventKind != "vad" {
			t.Fatalf("the first request is %q, want the voice activity one", held.eventKind)
		}
		gate.waitForCancellation(t, "vad")
		gate.waitForFinal(t).allow()
		if r := <-done; r.err != nil || r.text != "p1" {
			t.Errorf("%q, %v, want the recording recognised", r.text, r.err)
		}
		f.waitLogged(t, "looking for speech before recognising")
	})

	t.Run("Stop while Silero is asked about a piece", func(t *testing.T) {
		gate := newPieceTestGate(t)
		f := newFake(t, omnitest.Opts{Text: "p{n}", GateURL: gate.server.URL}, nil)
		st, err := piecesASR(t, f).Open(ctx, stream)
		if err != nil {
			t.Fatal(err)
		}
		pcm := speechAndPauses(3)
		if err := st.Send(pcm); err != nil {
			t.Fatal(err)
		}
		for _, question := range []string{"where to cut", "whether the piece has speech"} {
			held := gate.next(t)
			if held.eventKind != "vad" {
				t.Fatalf("%q is asked, want the voice activity request on %s", held.eventKind, question)
			}
			if question == "where to cut" {
				held.allow()
			}
		}
		// The piece is not claimed yet: Stop drops the question, and the
		// Final takes the whole recording.
		began := time.Now()
		if err := st.Finish(); err != nil {
			t.Fatal(err)
		}
		request := gate.waitForFinal(t)
		if took := time.Since(began); request.sampleCount != len(pcm)/2 || took >= vad.ModelTimeout {
			t.Errorf("a Final of %d samples after %v, want all %d without waiting for Silero", request.sampleCount, took, len(pcm)/2)
		}
		request.allow()
		if evs := drain(t, st); evs[len(evs)-1].Text != "p1" {
			t.Errorf("events %+v", evs)
		}
	})

	t.Run("a short tail", func(t *testing.T) {
		f := newFake(t, omnitest.Opts{}, nil)
		v, err := NewVAD(f.rt, f.model(VADSilero))
		if err != nil {
			t.Fatal(err)
		}
		cohere, qwen := f.asr(t, ASRCohere).WithVAD(v), f.asr(t, ASRAccurate).WithVAD(v)
		word := slices.Concat(silence(100*time.Millisecond), tone(150*time.Millisecond, 0.3), silence(600*time.Millisecond))
		for _, tc := range []struct {
			name string
			a    *ASR
			tail []byte
			want bool
		}{
			{"silence", cohere, silence(800 * time.Millisecond), true},
			{"a short word", cohere, word, false},
			{"over a second", cohere, silence(1500 * time.Millisecond), false},
			{"Qwen3-ASR keeping silence", qwen.keepingSilence(), silence(800 * time.Millisecond), true},
			{"Qwen3-ASR, whose Final asks", qwen, silence(800 * time.Millisecond), false},
		} {
			if got := (&live{a: tc.a, ctx: ctx}).silentTail(tc.tail); got != tc.want {
				t.Errorf("%s: left out %v, want %v", tc.name, got, tc.want)
			}
		}
	})

	t.Run("a dictation the preview heard", func(t *testing.T) {
		f := newFake(t, omnitest.Opts{Text: "p{n}"}, nil)
		st, err := qwenWithVAD(t, f).Open(ctx, stream)
		if err != nil {
			t.Fatal(err)
		}
		sendAll(t, st, tone(2500*time.Millisecond, 0.3))
		select {
		case ev := <-st.Events():
			if ev.Kind != asr.EventPartial {
				t.Fatalf("before Finish: %+v", ev)
			}
		case <-time.After(10 * time.Second):
			t.Fatal("no live partial")
		}
		if last := final(t, st); last.Text != "p1" {
			t.Errorf("final %q", last.Text)
		}
		// The preview's words are taken for speech: Stop does not wait for Silero.
		if asked := f.records("vad-timestamps"); len(asked) != 0 {
			t.Errorf("Silero was asked %d times about a recording the preview wrote words for", len(asked))
		}
	})

	// Recognised as before: Silero missing or failing, and other models.
	for _, tc := range []struct {
		name    string
		opts    omnitest.Opts
		id      string
		servers []string
		noVAD   bool
	}{
		{name: "without Silero", id: ASRAccurate, noVAD: true},
		{name: "when Silero fails", opts: omnitest.Opts{Mode: omnitest.ModeVADError}, id: ASRAccurate},
		{name: "another model", id: ASRParakeet, servers: []string{"parakeet_server"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := newFake(t, tc.opts, withServers(t, tc.servers...))
			a := f.asr(t, tc.id)
			if !tc.noVAD {
				v, err := NewVAD(f.rt, f.model(VADSilero))
				if err != nil {
					t.Fatal(err)
				}
				a = a.WithVAD(v)
			}
			if _, err := a.Transcribe(ctx, file(silence(2*time.Second))); err != nil || len(f.records("final")) != 1 {
				t.Errorf("%v, %d Final requests, want the recording sent", err, len(f.records("final")))
			}
		})
	}
}

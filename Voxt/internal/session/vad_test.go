package session

import (
	"bytes"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// speech says, frame by frame (100 ms), a recording of 7.5 s: 2 s of a
// quiet room, a second of speech, 2 s of quiet, half a second of speech,
// and 2 s of quiet.
func speech(n int) bool { return n >= 20 && n < 30 || n >= 50 && n < 55 }

const speechFrames = 75

// TestNothingHeardSaysWhy: a quiet room, an input turned down and a muted
// one end alike, without a trace in the history, but for what they say.
func TestNothingHeardSaysWhy(t *testing.T) {
	for want, level := range map[string]float64{ProblemNoSpeech: 0.0005, ProblemMicQuiet: 0.0002, ProblemMicMuted: 0} {
		t.Run(want, func(t *testing.T) {
			h := newHarness(t, &fakeFile{text: "never"}, &fakeLLM{text: "never"}, nil)
			h.audio.voice, h.audio.speaks = tone(asr.BytesPerSecond/10, 220, level), func(int) bool { return true }
			id := h.start()
			h.speak(id, 15)
			end := h.rec.wait(t)
			if end.State != Done || end.Problem == nil || end.Problem.Code != want || !end.Problem.HeardNothing() {
				t.Fatalf("end %s, %+v", end.State, end.Problem)
			}
			if e := h.hist.all(); len(e) != 0 || end.Recording {
				t.Errorf("kept %+v", e)
			}
		})
	}
}

// TestNoSpeechNotSent: a recording without speech ends without a word. A file transcriber gets no request. A stream gets no
// Finish, even if it started receiving audio after the hold.
func TestNoSpeechNotSent(t *testing.T) {
	t.Run("file", func(t *testing.T) {
		file := &fakeFile{text: "never"}
		llm := &fakeLLM{text: "never"}
		h := newHarness(t, file, llm, nil)
		h.audio.quiet = true
		id := h.start()
		h.speak(id, 15)
		end := h.rec.wait(t)
		if end.State != Done || end.Problem == nil || end.Problem.Code != ProblemNoSpeech || end.Inserted || end.Result != "" {
			t.Fatalf("end %+v", end)
		}
		if file.calls != 0 || len(llm.requests()) != 0 || len(h.text.pasted) != 0 || end.Timings.Sent != 0 || end.Timings.Audio < time.Second {
			t.Errorf("sent: %d calls, %d chats, %v of %v", file.calls, len(llm.requests()), end.Timings.Sent, end.Timings.Audio)
		}
		if got := statesString(h.states()); got != "recording recognizing done" {
			t.Errorf("states %s", got)
		}
		if e := h.hist.all(); len(e) != 0 || end.Recording {
			t.Errorf("history %+v", e)
		}
		if !h.logged("no speech") {
			t.Errorf("logs %q", h.logs)
		}
	})
	t.Run("stream", func(t *testing.T) {
		st := &fakeStreamer{final: "never"}
		llm := &fakeLLM{text: "never"}
		h := newHarness(t, st, llm, nil)
		h.audio.quiet = true
		id := h.start()
		h.speak(id, 15)
		end := h.rec.wait(t)
		if end.State != Done || end.Problem == nil || end.Problem.Code != ProblemNoSpeech || end.Result != "" || end.Partial != "" {
			t.Fatalf("end %+v", end)
		}
		s := st.streams[0]
		s.mu.Lock()
		sends, closed, done := s.sends, s.closed, s.done
		s.mu.Unlock()
		if sends != 0 || done || !closed || len(llm.requests()) != 0 {
			t.Errorf("stream: %d sends, finished %v, closed %v, %d chats", sends, done, closed, len(llm.requests()))
		}
	})
	// A hold-only gate sent audio but heard no speech: no Finish, no answer.
	t.Run("stream past the hold", func(t *testing.T) {
		st := &fakeStreamer{final: "the speech context"}
		llm := &fakeLLM{text: "never"}
		h := newHarness(t, st, llm, nil)
		h.audio.quiet = true
		id := h.start()
		h.speak(id, 70)
		end := h.rec.wait(t)
		if end.State != Done || end.Problem == nil || end.Problem.Code != ProblemNoSpeech || end.Result != "" || end.Inserted {
			t.Fatalf("end %+v", end)
		}
		s := st.streams[0]
		s.mu.Lock()
		sent, done, closed := pcmDuration(s.bytes), s.done, s.closed
		s.mu.Unlock()
		if done || !closed || len(llm.requests()) != 0 || len(h.text.pasted) != 0 {
			t.Errorf("stream: finished %v, closed %v, %d chats, pasted %q", done, closed, len(llm.requests()), h.text.pasted)
		}
		if sent <= 0 || end.Timings.Sent != sent {
			t.Errorf("sent %v, snapshot records %v", sent, end.Timings.Sent)
		}
		if entries := h.hist.all(); len(entries) != 0 {
			t.Errorf("history %+v", entries)
		}
		if !h.logged("no speech") {
			t.Errorf("logs %q", h.logs)
		}
	})
	// Speech that starts after the hold opened the gate is still heard.
	t.Run("stream speech after the hold", func(t *testing.T) {
		st := &fakeStreamer{final: "hello aura link"}
		h := newHarness(t, st, nil, nil)
		h.audio.speaks = func(n int) bool { return n >= 60 && n < 70 }
		id := h.start()
		h.speak(id, 75)
		end := h.rec.wait(t)
		if end.State != Done || end.Problem != nil || end.Result != "hello VoxtNew" || !end.Inserted {
			t.Fatalf("end %+v", end)
		}
	})
}

// TestTrimmedUpload: a file transcriber gets the speech without the silence
// around it and with the long pause shortened; the history keeps how much
// went. With the detection off, it gets the whole recording.
func TestTrimmedUpload(t *testing.T) {
	for _, off := range []bool{false, true} {
		file := &fakeFile{text: "hello aura link"}
		h := newHarness(t, file, nil, func(_ *Config, s *settings.Settings) { s.Audio.VAD.Off = off })
		h.audio.speaks = speech
		id := h.start()
		h.speak(id, speechFrames)
		end := h.rec.wait(t)
		if end.State != Done || end.Result != "hello VoxtNew" || !end.Inserted {
			t.Fatalf("off %v: end %+v", off, end)
		}
		if file.keepSilence != off {
			t.Errorf("off %v: FileRequest.KeepSilence = %v, want %v", off, file.keepSilence, off)
		}
		got := pcmDuration(file.bytes)
		e := h.hist.all()
		if len(e) != 1 || e[0].SentMS != got.Milliseconds() || e[0].AudioMS != end.Timings.Audio.Milliseconds() || end.Timings.Sent != got {
			t.Errorf("off %v: history %+v, sent %v", off, e, end.Timings.Sent)
		}
		if off {
			if got != end.Timings.Audio {
				t.Errorf("off: sent %v of %v", got, end.Timings.Audio)
			}
			continue
		}
		// 0.3 s before, 1 s, the 2 s pause as 0.4 s, 0.5 s, 0.3 s after
		// (and the detector's frames of hangover): about 2.5 s of 7.5.
		if got < 2300*time.Millisecond || got > 3200*time.Millisecond || end.Timings.Audio < 7*time.Second {
			t.Errorf("sent %v of %v", got, end.Timings.Audio)
		}
		t.Logf("sent %v of %v", got, end.Timings.Audio)
	}
}

// TestStreamHeldUntilSpeech: a streaming speech model gets nothing of the
// leading silence but the 300 ms before the speech, then everything,
// the pause included.
func TestStreamHeldUntilSpeech(t *testing.T) {
	st := &fakeStreamer{final: "hello aura link"}
	h := newHarness(t, st, nil, nil)
	h.audio.speaks = speech
	id := h.start()
	h.speak(id, speechFrames)
	end := h.rec.wait(t)
	if end.State != Done || end.Result != "hello VoxtNew" {
		t.Fatalf("end %+v", end)
	}
	s := st.streams[0]
	s.mu.Lock()
	sent := pcmDuration(s.bytes)
	s.mu.Unlock()
	// From 1.7 s (2 s, less the 300 ms before it) to the end.
	want := end.Timings.Audio - 1700*time.Millisecond
	if d := sent - want; d < -60*time.Millisecond || d > 60*time.Millisecond || end.Timings.Sent != sent {
		t.Errorf("sent %v (snapshot %v), want about %v of %v", sent, end.Timings.Sent, want, end.Timings.Audio)
	}
	if !h.logged("held back") {
		t.Errorf("logs %q", h.logs)
	}
}

// TestSpeechFromTheFirstToTheLastSample: a user who speaks the moment the
// recording starts and stops the moment they finish is heard from the
// first sample to the last (the speech model is already loaded): the
// skip-silence detection neither holds back speech that starts at once
// nor cuts the end, nothing of the head is lost on its way to the model,
// and audio that had not reached it when Stop came is sent before the
// final recognition.
func TestSpeechFromTheFirstToTheLastSample(t *testing.T) {
	for _, tc := range []struct {
		name   string
		stream bool
		vadOff bool
	}{
		{"stream", true, false},
		{"stream, detection off", true, true},
		{"file", false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			st := &fakeStreamer{final: "hello"}
			file := &fakeFile{text: "hello"}
			var prov asr.Provider = st
			if !tc.stream {
				prov = file
			}
			h := newHarness(t, prov, nil, func(_ *Config, s *settings.Settings) {
				s.Audio.Clean.Off = true
				s.Audio.VAD.Off = tc.vadOff
			})
			pcm := bytes.Repeat(frame, 10) // speech from the first sample to the last
			h.audio.file, h.audio.drained = pcm, make(chan struct{})
			id := h.start()
			select {
			case <-h.audio.drained: // the file just ended: the key is released now
			case <-time.After(5 * time.Second):
				t.Fatal("the recording did not run")
			}
			h.m.Stop(id)
			end := h.rec.wait(t)
			if end.State != Done || end.Result != "hello" {
				t.Fatalf("end %+v", end)
			}
			var got []byte
			if tc.stream {
				st.mu.Lock()
				ks := st.keepSilence
				st.mu.Unlock()
				if ks != tc.vadOff {
					t.Errorf("StreamRequest.KeepSilence = %v, want %v", ks, tc.vadOff)
				}
				s := st.streams[0]
				s.mu.Lock()
				got = append([]byte(nil), s.data...)
				s.mu.Unlock()
			} else {
				file.mu.Lock()
				got = append([]byte(nil), file.audio...)
				file.mu.Unlock()
			}
			if !bytes.Equal(got, pcm) {
				t.Errorf("the speech model got %d bytes; want the recording's %d, from its first sample through its last", len(got), len(pcm))
			}
		})
	}
}

func (h *harness) logged(s string) bool {
	h.mu.Lock()
	defer h.mu.Unlock()
	for _, l := range h.logs {
		if strings.Contains(l, s) {
			return true
		}
	}
	return false
}

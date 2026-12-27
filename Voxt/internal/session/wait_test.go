package session

import (
	"slices"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestWaiting: a recording says what it waits for once it waited longer
// than WaitNote: the microphone's first audio, then the speech model
// still starting (10-20: the first session after launch, the models
// loading, 5.9 s without audio). The recording itself goes on meanwhile
// (session_test.go's "slow services": all of it reaches the model once it
// is ready). A quick start says nothing.
func TestWaiting(t *testing.T) {
	for _, tc := range []struct {
		name      string
		micWait   time.Duration
		modelWait time.Duration
		want      []Wait // the distinct values Waiting took, in order
	}{
		{name: "quick", want: []Wait{WaitNone}},
		{name: "the microphone", micWait: 150 * time.Millisecond, want: []Wait{WaitNone, WaitMic, WaitNone}},
		{name: "the speech model", modelWait: 250 * time.Millisecond, want: []Wait{WaitNone, WaitModel, WaitNone}},
		{name: "both", micWait: 150 * time.Millisecond, modelWait: 300 * time.Millisecond, want: []Wait{WaitNone, WaitMic, WaitModel, WaitNone}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			st := &fakeStreamer{final: "hello", openWait: tc.modelWait}
			h := newHarness(t, st, nil, func(c *Config, _ *settings.Settings) { c.WaitNote = 60 * time.Millisecond })
			h.audio.startWait = tc.micWait
			id := h.start()
			h.rec.waitFor(t, "the stream", func(s Snapshot) bool { return !s.HeardAt.IsZero() && s.Waiting == WaitNone })
			h.speak(id, 5)
			end := h.rec.wait(t)
			if end.State != Done || end.Result != "hello" {
				t.Fatalf("end %+v", end)
			}
			var seen []Wait
			for _, s := range h.rec.all() {
				if len(seen) == 0 || seen[len(seen)-1] != s.Waiting {
					seen = append(seen, s.Waiting)
				}
				if s.Waiting == WaitMic && !s.HeardAt.IsZero() || s.Waiting != WaitNone && s.State != Recording && s.State != Recognizing {
					t.Errorf("waiting %q in %+v", s.Waiting, s)
				}
			}
			if !slices.Equal(seen, tc.want) {
				t.Errorf("waiting %q, want %q", seen, tc.want)
			}
		})
	}
}

// TestWaitingThroughDigitalSilence: a microphone that starts with digital
// silence (#4893: AirPods that were playing give 1.2–1.7 s of zeros while
// they change to their call mode, and what is said then is lost) has not
// started: the session waits for the microphone until its first sound,
// and the recording's time counts from there while CapturedAt still tracks
// capture start for limit warnings. Silence longer than silentStartMax is
// an input that is muted, not one that starts, and silence that begins
// after silentStartWindow is the user's.
func TestWaitingThroughDigitalSilence(t *testing.T) {
	const maxFrames = int(silentStartMax / fakeFrame)
	for _, tc := range []struct {
		name string
		// The audio: sound frames, then silent ones, then sound.
		sound, silent int
		// stopAt: the user stops after this many frames (0: after the
		// first sound that follows the silence).
		stopAt int
		// unheard: how often the microphone, once heard, is not any more.
		unheard int
		// waits: the session waited for the microphone in its silence.
		waits bool
		log   string
	}{
		{name: "a headset changing its mode", silent: 14, waits: true, log: "1.4s of digital silence before its first sound"},
		{name: "sound from before the change first", sound: 1, silent: 14, unheard: 1, waits: true, log: "1.4s of digital silence before its first sound"},
		{name: "a muted input", silent: 1000, waits: true, log: "only digital silence for 5s"},
		{name: "stopped in the silence", silent: 1000, stopAt: 8, waits: true, log: "only digital silence, "},
		{name: "silence after the start", sound: 6, silent: 14},
	} {
		t.Run(tc.name, func(t *testing.T) {
			st := &fakeStreamer{final: "hello"}
			h := newHarness(t, st, nil, func(c *Config, _ *settings.Settings) { c.WaitNote = time.Nanosecond })
			h.audio.silentLead, h.audio.soundFirst = tc.silent, tc.sound
			id := h.start()
			stopAt := tc.stopAt
			if stopAt == 0 {
				stopAt = tc.sound + min(tc.silent, maxFrames) + 5
				h.rec.waitFor(t, "the first sound after the silence", func(s Snapshot) bool {
					return !s.HeardAt.IsZero() && h.audio.recorded() >= stopAt-5
				})
			}
			h.speak(id, stopAt)
			end := h.rec.wait(t)
			heard, unheard, silentSeen := false, 0, false
			for _, s := range h.rec.all() {
				if s.State != Recording {
					if s.Waiting == WaitMic {
						t.Errorf("waiting for microphone outside Recording: %+v", s)
					}
					continue
				}
				now := !s.HeardAt.IsZero()
				if s.Waiting == WaitMic && now {
					t.Errorf("waiting for a microphone that was heard: %+v", s)
				}
				if heard && !now {
					unheard++
				}
				heard = now
				// noteStarted atomically clears WaitMic while undecided, so
				// Waiting == WaitMic with Device set can only come from
				// observed digital silence.
				silentSeen = silentSeen || s.Waiting == WaitMic && s.Device != ""
			}
			if end.Waiting != WaitNone {
				t.Errorf("terminal snapshot still waiting: %+v", end)
			}
			if unheard != tc.unheard {
				t.Errorf("the microphone was heard and then not %d times, want %d", unheard, tc.unheard)
			}
			if silentSeen != tc.waits {
				t.Errorf("waited for the microphone in its silence: %v, want %v", silentSeen, tc.waits)
			}
			if tc.waits && tc.stopAt == 0 && (end.CapturedAt.IsZero() || !end.HeardAt.After(end.CapturedAt)) {
				t.Errorf("expected CapturedAt < HeardAt after silent start, got CapturedAt=%v HeardAt=%v", end.CapturedAt, end.HeardAt)
			}
			if tc.log != "" && !h.logged(tc.log) {
				t.Errorf("the log does not say %q", tc.log)
			}
			if tc.log == "" && h.logged("digital silence") {
				t.Error("the log speaks of digital silence at the start")
			}
		})
	}
}

// TestWaitingClearsOnCaptureStarted: when WaitNote fires before
// capture.started, capture.started refreshes Snapshot.Waiting immediately
// instead of leaving WaitMic stale until the first PCM frame arrives.
func TestWaitingClearsOnCaptureStarted(t *testing.T) {
	st := &fakeStreamer{final: "hello"}
	h := newHarness(t, st, nil, func(c *Config, _ *settings.Settings) { c.WaitNote = time.Nanosecond })
	startGate, pcmGate := make(chan struct{}), make(chan struct{})
	h.audio.startGate, h.audio.pcmGate = startGate, pcmGate
	id := h.start()
	h.rec.waitFor(t, "waiting for mic before capture.started", func(s Snapshot) bool {
		return s.State == Recording && s.Waiting == WaitMic && s.Device == ""
	})
	close(startGate)
	h.rec.waitFor(t, "capture.started clears WaitMic before first PCM", func(s Snapshot) bool {
		return s.State == Recording && s.Device != "" && s.HeardAt.IsZero() && s.Waiting == WaitNone
	})
	close(pcmGate)
	h.speak(id, 3)
	if end := h.rec.wait(t); end.State != Done || end.Result != "hello" {
		t.Fatalf("end %+v", end)
	}
}

func TestDigitalSilence(t *testing.T) {
	zeros := make([]byte, len(frame))
	if !digitalSilence(nil) || !digitalSilence(zeros) {
		t.Fatal("expected digitalSilence to return true for empty and all-zero slices")
	}
	for _, pos := range []int{0, 1, len(zeros) / 2, len(zeros) - 1} {
		buf := make([]byte, len(frame))
		buf[pos] = 1
		if digitalSilence(buf) {
			t.Fatalf("expected digitalSilence to return false when byte %d is non-zero", pos)
		}
	}
	if allocs := testing.AllocsPerRun(100, func() {
		if !digitalSilence(zeros) {
			t.Fatal("expected true")
		}
		if digitalSilence(frame) {
			t.Fatal("expected false")
		}
	}); allocs != 0 {
		t.Fatalf("digitalSilence allocated %v times per run, want 0", allocs)
	}
}

// TestWaitingAfterStop: stopped before the speech model is ready, the
// session says it waits for it while it recognises.
func TestWaitingAfterStop(t *testing.T) {
	st := &fakeStreamer{final: "late", openWait: 400 * time.Millisecond}
	h := newHarness(t, st, nil, func(c *Config, _ *settings.Settings) { c.WaitNote = 30 * time.Millisecond })
	id := h.start()
	h.rec.waitFor(t, "waiting for the model", func(s Snapshot) bool { return s.Waiting == WaitModel })
	h.m.Stop(id)
	h.rec.waitFor(t, "recognising, still waiting", func(s Snapshot) bool { return s.State == Recognizing && s.Waiting == WaitModel })
	if end := h.rec.wait(t); end.State != Done || end.Result != "late" {
		t.Errorf("end %+v", end)
	}
}

// TestModelStartAfterStop: a speech model still starting at Stop does not
// use up recognition's limit (behavior.md 5.5a).
func TestModelStartAfterStop(t *testing.T) {
	for _, tc := range []struct {
		name        string
		open, start time.Duration
		state       State
	}{
		{"its own start bound", 400 * time.Millisecond, time.Minute, Done},
		{"none", time.Hour, 0, Failed}, // the limit still bounds an Open that never answers
	} {
		t.Run(tc.name, func(t *testing.T) {
			st := &fakeStreamer{final: "late", openWait: tc.open, start: tc.start}
			h := newHarness(t, st, nil, func(c *Config, _ *settings.Settings) {
				c.WaitNote, c.ASRTimeout, c.ASRPerSecond = 30*time.Millisecond, 50*time.Millisecond, time.Nanosecond
			})
			id := h.start()
			h.rec.waitFor(t, "waiting for the model", func(s Snapshot) bool { return s.Waiting == WaitModel })
			h.m.Stop(id)
			if end := h.rec.wait(t); end.State != tc.state || tc.state == Done && end.Result != "late" ||
				tc.state == Failed && (end.Problem == nil || end.Problem.Code != ProblemASR) {
				t.Errorf("end %+v, want %s", end, tc.state)
			}
		})
	}
}

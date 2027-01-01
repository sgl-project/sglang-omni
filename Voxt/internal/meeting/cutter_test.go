package meeting

import (
	"encoding/binary"
	"testing"
	"time"
)

func synthPCM(ms int, loud bool) []byte {
	n := cutterRate * ms / 1000
	out := make([]byte, n*2)
	amp := int16(0)
	if loud {
		amp = 12000
	}
	for i := 0; i < n; i++ {
		binary.LittleEndian.PutUint16(out[i*2:], uint16(amp))
	}
	return out
}

func concat(parts ...[]byte) []byte {
	var out []byte
	for _, p := range parts {
		out = append(out, p...)
	}
	return out
}

func TestCutterSilenceCut(t *testing.T) {
	var c Cutter
	out := c.Push(concat(synthPCM(1200, true), synthPCM(500, false)))
	if len(out) != 1 {
		t.Fatalf("want 1 utterance, got %d", len(out))
	}
	if out[0].End-out[0].Start < cutterMinUtterance {
		t.Fatalf("too short %v", out[0].End-out[0].Start)
	}
	rest := c.Push(synthPCM(800, true))
	rest = append(rest, c.Push(synthPCM(500, false))...)
	if len(rest) != 1 {
		t.Fatalf("want second utterance, got %d", len(rest))
	}
}

func TestCutterDiscardsShortCough(t *testing.T) {
	var c Cutter
	out := c.Push(concat(synthPCM(300, true), synthPCM(500, false)))
	if len(out) != 0 {
		t.Fatalf("short cough should be discarded, got %d", len(out))
	}
}

func TestCutterMaxSegmentQuietCut(t *testing.T) {
	var c Cutter
	// 8 s loud with a 100 ms dip in the last second.
	loud := synthPCM(7900, true)
	quiet := synthPCM(100, false)
	louder := synthPCM(1000, true)
	out := c.Push(concat(loud, quiet, louder))
	var forced Utterance
	for _, u := range out {
		if u.End-u.Start >= cutterMaxSegment-time.Second {
			forced = u
		}
	}
	if forced.End == 0 {
		t.Fatal("expected forced cut before 8 s")
	}
	if forced.End-forced.Start > cutterMaxSegment+cutterFrame {
		t.Fatalf("forced utterance too long: %v", forced.End-forced.Start)
	}
}

func TestCutterFlush(t *testing.T) {
	var c Cutter
	_ = c.Push(synthPCM(600, true))
	fl := c.Flush()
	if len(fl) != 1 {
		t.Fatalf("flush want 1, got %d", len(fl))
	}
	if fl[0].End-fl[0].Start < 600*time.Millisecond {
		t.Fatalf("flush duration %v", fl[0].End-fl[0].Start)
	}
}

func ampPCM(ms int, amp int16) []byte {
	n := cutterRate * ms / 1000
	out := make([]byte, n*2)
	for i := 0; i < n; i++ {
		v := amp
		if i%40 >= 20 {
			v = -amp
		}
		binary.LittleEndian.PutUint16(out[i*2:], uint16(v))
	}
	return out
}

// #4683: Cutter ignores stationary appliance noise (with Silero or on energy
// fallback) while still cutting quiet human speech below the old RMS 800 floor.
func TestCutterRejectsStationaryNoiseAndKeepsQuietSpeech(t *testing.T) {
	t.Run("with silero model", func(t *testing.T) {
		var c Cutter
		ms := &chunkedModelStream{chunk: 512, prob: 0.05}
		c.SetModel(ms)
		if out := c.Push(ampPCM(8000, 1200)); len(out) != 0 {
			t.Fatalf("loud non-speech produced %d utterances", len(out))
		}
		if fl := c.Flush(); len(fl) != 0 {
			t.Fatalf("flush after non-speech produced %d utterances", len(fl))
		}
		// Quiet speech (-45 dBFS, well below old RMS 800) with high Silero prob.
		ms.prob = 0.9
		_ = c.Push(ampPCM(800, 180))
		ms.prob = 0.05
		out := c.Push(synthPCM(600, false))
		if len(out) != 1 {
			t.Fatalf("quiet speech with Silero produced %d utterances, want 1", len(out))
		}
	})
	t.Run("energy fallback", func(t *testing.T) {
		// Stationary -32 dBFS noise (RMS 820, above the old fixed 800 threshold)
		// must stop triggering after floor adaptation instead of emitting endless chunks.
		var c Cutter
		_ = c.Push(ampPCM(3500, 820))
		if out := c.Push(ampPCM(8000, 820)); len(out) != 0 {
			t.Fatalf("stationary appliance noise emitted %d ongoing utterances", len(out))
		}
		// Quiet speech (-38 dBFS, RMS 410, below the old 800 threshold) in a quiet room.
		var quietCutter Cutter
		out := quietCutter.Push(concat(synthPCM(500, false), ampPCM(800, 410), synthPCM(600, false)))
		if len(out) != 1 {
			t.Fatalf("quiet speech produced %d utterances, want 1", len(out))
		}
		// Impulsive typing clicks (20 ms bursts every 180 ms in a quiet room) must
		// not start an utterance when Silero is absent.
		var typingCutter Cutter
		var typing []byte
		for range 25 {
			typing = append(typing, ampPCM(20, 3000)...)
			typing = append(typing, ampPCM(160, 100)...)
		}
		if out := typingCutter.Push(typing); len(out) != 0 {
			t.Fatalf("typing clicks emitted %d utterances, want 0", len(out))
		}
		if fl := typingCutter.Flush(); len(fl) != 0 {
			t.Fatalf("typing clicks left %d buffered utterances, want 0", len(fl))
		}
	})
}

// TestCutterKeepsTheEndOfALongSentence: a sentence cut at the longest
// utterance leaves up to a second of speech for the next one, which is kept
// also when the speaker stops right after the cut.
func TestCutterKeepsTheEndOfALongSentence(t *testing.T) {
	for _, said := range []time.Duration{7 * time.Second, 7300 * time.Millisecond, 13300 * time.Millisecond} {
		t.Run(said.String(), func(t *testing.T) {
			var c Cutter
			us := c.Push(speechPCM(said, cutterRate))
			us = append(us, c.Push(silencePCM(2*time.Second, cutterRate))...)
			us = append(us, c.Flush()...)
			var end time.Duration
			for _, u := range us {
				if u.Start > end {
					t.Errorf("nothing covers %v to %v", end, u.Start)
				}
				end = u.End
			}
			if end < said {
				t.Fatalf("utterances end at %v, speech at %v", end, said)
			}
		})
	}
}

// TestCutterDropsSilenceLeftByACut: what a cut leaves is not kept for being
// left; without speech in it there is no utterance.
func TestCutterDropsSilenceLeftByACut(t *testing.T) {
	var c Cutter
	us := c.Push(speechPCM(6600*time.Millisecond, cutterRate))
	us = append(us, c.Push(silencePCM(3*time.Second, cutterRate))...)
	us = append(us, c.Flush()...)
	if len(us) != 1 {
		t.Fatalf("%d utterances, want the sentence alone", len(us))
	}
}

// TestCutterKeepsAShortLastWord: the last word after a cut is part of the
// sentence, also when alone it would be too short for an utterance.
func TestCutterKeepsAShortLastWord(t *testing.T) {
	var c Cutter
	us := c.Push(concat(speechPCM(6700*time.Millisecond, cutterRate), silencePCM(120*time.Millisecond, cutterRate),
		speechPCM(250*time.Millisecond, cutterRate), silencePCM(2*time.Second, cutterRate)))
	if len(us) != 2 || us[1].End < 7070*time.Millisecond {
		t.Fatalf("%d utterances, want the last word kept", len(us))
	}
}

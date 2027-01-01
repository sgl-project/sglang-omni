package voiceprint

import (
	"context"
	"encoding/binary"
	"math"
	"testing"
	"time"
)

// freqEncoder maps distinct tone frequencies to distinct speaker embeddings so
// tests can construct mixed owner + non-owner multi-segment recordings cleanly.
type freqEncoder struct {
	ownerVec Vector
	otherVec Vector
}

func (f freqEncoder) Encode(_ context.Context, pcm []byte) (Vector, error) {
	// Estimate dominant zero-crossing frequency: ~300 Hz = owner, ~900 Hz = other.
	n := len(pcm) / 2
	if n < 2 {
		return Vector{}, ErrTooShort
	}
	crossings := 0
	prev := int16(binary.LittleEndian.Uint16(pcm[0:2]))
	for i := 1; i < n; i++ {
		cur := int16(binary.LittleEndian.Uint16(pcm[i*2 : i*2+2]))
		if (prev <= 0 && cur > 0) || (prev >= 0 && cur < 0) {
			crossings++
		}
		prev = cur
	}
	estHz := float64(crossings) * float64(SampleRate) / (2.0 * float64(n))
	if estHz < 600 {
		return f.ownerVec, nil
	}
	return f.otherVec, nil
}

func toneSegment(seconds, hz, amp float64) []byte {
	n := int(seconds * SampleRate)
	out := make([]byte, n*2)
	for i := range n {
		v := int16(amp * 32767 * math.Sin(2*math.Pi*hz*float64(i)/SampleRate))
		binary.LittleEndian.PutUint16(out[i*2:], uint16(v))
	}
	return out
}

func silenceSegment(seconds float64) []byte {
	return make([]byte, int(seconds*SampleRate)*2)
}

func TestFilterOwnerPCMExcisesNonOwnerSegments(t *testing.T) {
	var ownerVec, otherVec Vector
	ownerVec[0], ownerVec[1] = 0.92, 0.39
	otherVec[0], otherVec[1], otherVec[2] = 0.05, 0.05, 0.99
	p, err := BuildProfile("aux.voiceprint-campplus", []Vector{ownerVec}, time.Now())
	if err != nil {
		t.Fatalf("BuildProfile: %v", err)
	}
	enc := freqEncoder{ownerVec: ownerVec, otherVec: otherVec}

	// Recording: [owner 1.5s] [silence 0.6s] [other 1.5s] [silence 0.6s] [owner 1.5s]
	var mixed []byte
	mixed = append(mixed, silenceSegment(0.2)...)
	mixed = append(mixed, toneSegment(1.5, 300, 0.35)...)
	mixed = append(mixed, silenceSegment(0.6)...)
	mixed = append(mixed, toneSegment(1.5, 900, 0.35)...)
	mixed = append(mixed, silenceSegment(0.6)...)
	mixed = append(mixed, toneSegment(1.5, 300, 0.35)...)
	mixed = append(mixed, silenceSegment(0.2)...)

	res, err := FilterOwnerPCM(context.Background(), enc, p, mixed, DefaultThreshold)
	if err != nil {
		t.Fatalf("FilterOwnerPCM: %v", err)
	}
	if !res.Matched || !res.Filtered {
		t.Fatalf("res = %+v, want Matched=true Filtered=true", res)
	}
	if res.KeptSegments != 2 || res.DroppedSegments != 1 {
		t.Fatalf("kept=%d dropped=%d, want kept=2 dropped=1", res.KeptSegments, res.DroppedSegments)
	}
	// Filtered PCM should be roughly ~3.3s (2 owner segments + padding + cut gap), far shorter than 6.1s.
	gotDur := pcmDuration(len(res.PCM))
	if gotDur < 2500*time.Millisecond || gotDur > 4200*time.Millisecond {
		t.Fatalf("filtered PCM duration = %v, want ~3.3s", gotDur)
	}
}

func TestFilterOwnerPCMAllOwnerSkipsReencode(t *testing.T) {
	var ownerVec, otherVec Vector
	ownerVec[0], ownerVec[1] = 0.92, 0.39
	otherVec[2] = 1.0
	p, err := BuildProfile("aux.voiceprint-campplus", []Vector{ownerVec}, time.Now())
	if err != nil {
		t.Fatalf("BuildProfile: %v", err)
	}
	enc := freqEncoder{ownerVec: ownerVec, otherVec: otherVec}

	var ownerOnly []byte
	ownerOnly = append(ownerOnly, silenceSegment(0.2)...)
	ownerOnly = append(ownerOnly, toneSegment(1.5, 300, 0.35)...)
	ownerOnly = append(ownerOnly, silenceSegment(0.6)...)
	ownerOnly = append(ownerOnly, toneSegment(1.5, 300, 0.35)...)
	ownerOnly = append(ownerOnly, silenceSegment(0.2)...)

	res, err := FilterOwnerPCM(context.Background(), enc, p, ownerOnly, DefaultThreshold)
	if err != nil {
		t.Fatalf("FilterOwnerPCM: %v", err)
	}
	if !res.Matched || res.Filtered {
		t.Fatalf("res = %+v, want Matched=true Filtered=false", res)
	}
	if res.KeptSegments != 2 || res.DroppedSegments != 0 {
		t.Fatalf("kept=%d dropped=%d, want 2/0", res.KeptSegments, res.DroppedSegments)
	}
}

func TestFilterOwnerPCMAllOtherRejected(t *testing.T) {
	var ownerVec, otherVec Vector
	ownerVec[0] = 1.0
	otherVec[2] = 1.0
	p, err := BuildProfile("aux.voiceprint-campplus", []Vector{ownerVec}, time.Now())
	if err != nil {
		t.Fatalf("BuildProfile: %v", err)
	}
	enc := freqEncoder{ownerVec: ownerVec, otherVec: otherVec}

	var otherOnly []byte
	otherOnly = append(otherOnly, silenceSegment(0.2)...)
	otherOnly = append(otherOnly, toneSegment(1.5, 900, 0.35)...)
	otherOnly = append(otherOnly, silenceSegment(0.6)...)
	otherOnly = append(otherOnly, toneSegment(1.5, 900, 0.35)...)

	res, err := FilterOwnerPCM(context.Background(), enc, p, otherOnly, DefaultThreshold)
	if err != nil {
		t.Fatalf("FilterOwnerPCM: %v", err)
	}
	if res.Matched {
		t.Fatalf("res = %+v, want Matched=false", res)
	}
}

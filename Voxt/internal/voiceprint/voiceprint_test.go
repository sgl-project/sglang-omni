package voiceprint

import (
	"context"
	"math"
	"testing"
	"time"
)

type stubEncoder struct {
	vec Vector
	err error
}

func (s stubEncoder) Encode(context.Context, []byte) (Vector, error) {
	return s.vec, s.err
}

func sinePCM(seconds float64, amp float64) []byte {
	n := int(seconds * SampleRate)
	out := make([]byte, n*2)
	for i := range n {
		v := int16(amp * 32767 * math.Sin(2*math.Pi*440*float64(i)/SampleRate))
		out[2*i] = byte(v)
		out[2*i+1] = byte(v >> 8)
	}
	return out
}

func TestProfileBuildAndVerify(t *testing.T) {
	var owner1, owner2, other Vector
	owner1[0], owner1[1] = 0.9, 0.4
	owner2[0], owner2[1] = 0.85, 0.52
	other[0], other[1], other[2] = 0.1, 0.1, 0.98

	p, err := BuildProfile("aux.voiceprint-campplus", []Vector{owner1, owner2}, time.Now())
	if err != nil {
		t.Fatalf("BuildProfile: %v", err)
	}
	if p.SampleCount() != 2 {
		t.Fatalf("SampleCount = %d, want 2", p.SampleCount())
	}

	pcm := sinePCM(1.0, 0.3)
	resOwner, err := VerifyPCM(context.Background(), stubEncoder{vec: owner1}, p, pcm, DefaultThreshold)
	if err != nil {
		t.Fatalf("VerifyPCM owner: %v", err)
	}
	if !resOwner.Matched || resOwner.Score < 0.95 {
		t.Fatalf("owner verify = %+v, want matched with high score", resOwner)
	}

	resOther, err := VerifyPCM(context.Background(), stubEncoder{vec: other}, p, pcm, DefaultThreshold)
	if err != nil {
		t.Fatalf("VerifyPCM other: %v", err)
	}
	if resOther.Matched || resOther.Score >= DefaultThreshold {
		t.Fatalf("other verify = %+v, want rejected", resOther)
	}
}

func TestAppendSampleCapsAtEight(t *testing.T) {
	var p Profile
	for i := range 10 {
		var v Vector
		v[i%Dim] = 1
		var err error
		p, err = AppendSample(&p, "aux.voiceprint-campplus", v, time.Now())
		if err != nil {
			t.Fatalf("AppendSample %d: %v", i, err)
		}
	}
	if p.SampleCount() != 8 {
		t.Fatalf("SampleCount = %d, want 8", p.SampleCount())
	}
}

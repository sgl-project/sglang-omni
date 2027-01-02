package meeting

import (
	"bytes"
	"context"
	"math"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

func TestPersonalVoice(t *testing.T) {
	ctx := t.Context()
	sample := bytes.Repeat([]byte{0, 100, 0, 156}, asr.BytesPerSecond)
	var next = voiceVector{3, 4}
	consent, cancel := context.WithCancel(ctx)
	defer cancel()
	calls := 0
	m := VoiceModel{consent: consent, revoke: cancel, encode: func(_ context.Context, clips [][]byte) ([]voiceVector, error) {
		calls++
		if len(clips) != 1 {
			t.Fatalf("clips %d", len(clips))
		}
		if len(clips[0]) < 2*asr.BytesPerSecond || len(clips[0]) > 12*asr.BytesPerSecond {
			t.Fatalf("outside the native encoder length range: %d bytes", len(clips[0]))
		}
		if calls > 1 && !bytes.Equal(clips[0], sample[:2*asr.BytesPerSecond]) {
			t.Fatal("short speech must repeat only its own samples")
		}
		return []voiceVector{next}, nil
	}}
	for _, invalid := range [][]byte{sample[:asr.BytesPerSecond], make([]byte, len(sample)), make([]byte, 13*asr.BytesPerSecond)} {
		if _, err := m.PersonalVoice(ctx, invalid); err == nil {
			t.Fatal("accepted an unsuitable sample")
		}
	}
	if calls != 0 {
		t.Fatal("encoded unsuitable sample")
	}
	v, err := m.PersonalVoice(ctx, sample)
	if err != nil {
		t.Fatal(err)
	}
	next = voiceVector{6, 8}
	if ok, err := v.Matches(ctx, sample[:asr.BytesPerSecond]); !ok || err != nil {
		t.Fatalf("same voice: %v %v", ok, err)
	}
	next = voiceVector{-4, 3}
	if ok, err := v.Matches(ctx, sample[:asr.BytesPerSecond]); ok || err != nil {
		t.Fatalf("other voice: %v %v", ok, err)
	}
	next = voiceVector{float32(math.NaN())}
	if ok, err := v.Matches(ctx, sample[:asr.BytesPerSecond]); ok || err == nil {
		t.Fatal("invalid encoder output accepted")
	}
	v.Revoke()
	if ok, err := v.Matches(ctx, sample[:asr.BytesPerSecond]); ok || err == nil || calls != 4 {
		t.Fatal("revoked model was used")
	}
}

func TestPersonalVoiceRevocationCancelsEncoder(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	started := make(chan struct{})
	v := PersonalVoice{model: &VoiceModel{consent: ctx, revoke: cancel, encode: func(ctx context.Context, _ [][]byte) ([]voiceVector, error) {
		close(started)
		<-ctx.Done()
		return []voiceVector{{1}}, nil
	}}, sample: voiceVector{1}}
	result := make(chan error, 1)
	go func() {
		_, err := v.Matches(t.Context(), bytes.Repeat([]byte{0, 100, 0, 156}, asr.BytesPerSecond/2))
		result <- err
	}()
	<-started
	v.Revoke()
	if err := <-result; err == nil {
		t.Fatal("accepted a result after revocation")
	}
}

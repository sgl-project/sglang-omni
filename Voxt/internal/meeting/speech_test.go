package meeting

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

type fakeModelStream struct {
	probs [][]float64
	call  int
	thr   float64
}

func (f *fakeModelStream) Feed(pcm []byte) ([]float64, error) {
	if f.call >= len(f.probs) {
		return nil, nil
	}
	p := f.probs[f.call]
	f.call++
	return p, nil
}

func (f *fakeModelStream) Chunk() int         { return vad.DefaultRate / 50 }
func (f *fakeModelStream) Threshold() float64 { return f.thr }
func (f *fakeModelStream) Close()             {}

func TestSpeechModelThreshold(t *testing.T) {
	ms := &fakeModelStream{
		thr: 0.5,
		probs: [][]float64{
			{0.9},
			{0.1, 0.1},
			{0.1},
		},
	}
	s := NewSpeech(cutterRate, ms)
	speak, _ := s.Push(synthPCM(10, true))
	if !speak {
		t.Fatal("expected speech on high probability")
	}
	speak, _ = s.Push(synthPCM(30, true))
	if speak {
		t.Fatal("expected no speech on low probability")
	}
	speak, silence := s.Push(synthPCM(100, false))
	if speak {
		t.Fatal("still no speech")
	}
	if silence < 90*time.Millisecond {
		t.Fatalf("silence %v too short", silence)
	}
}

func TestSpeechEnergyFallback(t *testing.T) {
	s := NewSpeech(cutterRate, nil)
	speak, _ := s.Push(synthPCM(300, true))
	if !speak {
		t.Fatal("loud PCM should register as speech")
	}
	var silence time.Duration
	for i := 0; i < 6; i++ {
		_, silence = s.Push(synthPCM(200, false))
		if silence >= 400*time.Millisecond {
			return
		}
	}
	t.Fatalf("silence %v after quiet", silence)
}

type chunkedModelStream struct {
	chunk int
	buf   int
	prob  float64
}

func (c *chunkedModelStream) Feed(pcm []byte) ([]float64, error) {
	c.buf += len(pcm) / 2
	var out []float64
	for c.buf >= c.chunk {
		c.buf -= c.chunk
		out = append(out, c.prob)
	}
	return out, nil
}
func (c *chunkedModelStream) Chunk() int         { return c.chunk }
func (c *chunkedModelStream) Threshold() float64 { return 0.5 }
func (c *chunkedModelStream) Close()             {}

// Silero scores 512-sample (32 ms) chunks while Speech pushes 10 ms frames:
// frames that do not finish a chunk must hold the previous speech verdict
// instead of flickering to silence.
func TestSpeechModelHoldsStateAcrossSubChunkFrames(t *testing.T) {
	ms := &chunkedModelStream{chunk: 512, prob: 0.9}
	s := NewSpeech(cutterRate, ms)
	// First 40 ms reaches 640 samples -> one 512-sample chunk scored as speech.
	speak, _ := s.Push(synthPCM(40, true))
	if !speak {
		t.Fatal("expected speech once first 512-sample chunk completed")
	}
	// Next 10 ms (160 samples, 288 buffered < 512) produces no new probability;
	// speaking must remain true instead of dropping to false.
	speak, silence := s.Push(synthPCM(10, true))
	if !speak || silence != 0 {
		t.Fatalf("sub-chunk frame flickered: speak=%v silence=%v", speak, silence)
	}
	// Once speech stops (prob drops), silence accumulates cleanly.
	ms.prob = 0.05
	speak, silence = s.Push(synthPCM(200, false))
	if speak || silence < 150*time.Millisecond {
		t.Fatalf("after speech ended: speak=%v silence=%v", speak, silence)
	}
}

// #4683: meeting-end / phrase-end detection on the energy fallback must not
// treat stationary appliance noise (-35 dBFS) as ongoing speech forever.
func TestSpeechEnergyFallbackAdaptsToStationaryNoise(t *testing.T) {
	s := NewSpeech(cutterRate, nil)
	if speak, _ := s.Push(synthPCM(500, true)); !speak {
		t.Fatal("speech did not start")
	}
	// 4 s of stationary -35 dBFS appliance hum (above InitFloorDB + OnsetDB).
	ac := make([]byte, cutterRate*4*2)
	const amp = int16(580) // about -35 dBFS RMS
	for i := 0; i < len(ac)/2; i++ {
		v := amp
		if i%2 == 1 {
			v = -amp
		}
		ac[i*2] = byte(v)
		ac[i*2+1] = byte(v >> 8)
	}
	speak, silence := s.Push(ac)
	if speak || silence < silenceFinalizeLive {
		t.Fatalf("stationary appliance noise kept looking like speech: speak=%v silence=%v", speak, silence)
	}
}

package doubao

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

func samplePCM(n int) []byte {
	buf := make([]byte, n)
	for i := range buf {
		buf[i] = byte((i*31 + i/7) & 0xFF)
	}
	return buf
}

func BenchmarkEncodeAudioGzip(b *testing.B) {
	// 200 ms of 16 kHz mono 16-bit PCM = 6400 bytes (Doubao streaming packet size).
	frame := Frame{
		Type:        AudioOnlyRequest,
		Flags:       FlagSeq,
		Compression: CompGzip,
		Seq:         2,
		Payload:     samplePCM(6400),
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := Encode(frame); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkEncodeAudioNone(b *testing.B) {
	frame := Frame{
		Type:        AudioOnlyRequest,
		Flags:       FlagSeq,
		Compression: CompNone,
		Seq:         2,
		Payload:     samplePCM(6400),
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := Encode(frame); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkDecodeServerResponseGzip(b *testing.B) {
	wire, err := Encode(Frame{
		Type:          FullServerResponse,
		Flags:         FlagSeq,
		Serialization: SerJSON,
		Compression:   CompGzip,
		Seq:           5,
		Payload:       []byte(`{"result":{"text":"Hello from Voxt streaming ASR benchmark."}}`),
	})
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := Decode(wire); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkRechunk200ms(b *testing.B) {
	chunk := samplePCM(3200)
	r := asr.Rechunk{Size: 6400}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = r.Add(chunk)
	}
}

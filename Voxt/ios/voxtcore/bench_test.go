package voxtcore

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

func BenchmarkCallLanguages(b *testing.B) {
	c := &Calls{}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out := c.Call("", MethodLanguages, nil)
		if len(out) == 0 {
			b.Fatal("empty reply")
		}
	}
}

func BenchmarkCallPresets(b *testing.B) {
	c := &Calls{}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out := c.Call("", MethodPresets, nil)
		if len(out) == 0 {
			b.Fatal("empty reply")
		}
	}
}

func BenchmarkCallSpeechPresets(b *testing.B) {
	c := &Calls{}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out := c.Call("", MethodSpeechPresets, nil)
		if len(out) == 0 {
			b.Fatal("empty reply")
		}
	}
}

func BenchmarkCallProcessRewrite(b *testing.B) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"choices":[{"message":{"content":"Polished answer."},"finish_reason":"stop"}],"usage":{"prompt_tokens":42,"completion_tokens":8}}`)
	}))
	defer srv.Close()

	params, err := json.Marshal(ProcessRequest{
		Task:         "rewrite",
		Text:         "hello world this is a quick voice note",
		Instruction:  "clean up",
		MainLanguage: "en",
		Provider: Provider{
			Preset:  "custom",
			BaseURL: srv.URL + "/v1",
			Model:   "bench-model",
			Key:     "sk-bench",
		},
	})
	if err != nil {
		b.Fatal(err)
	}
	c := &Calls{HTTP: srv.Client()}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out := c.Call("bench-process", MethodProcess, params)
		if len(out) == 0 {
			b.Fatal("empty reply")
		}
	}
}

func BenchmarkCallTranscribeWAV(b *testing.B) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"text":"hello world","language":"en"}`)
	}))
	defer srv.Close()

	// 5 seconds of 16 kHz mono PCM WAV (~160 KB) to exercise multipart upload sizing.
	pcm := make([]byte, 5*asr.BytesPerSecond)
	wav := asr.WAV(pcm, asr.SampleRate)
	path := filepath.Join(b.TempDir(), "bench.wav")
	if err := os.WriteFile(path, wav, 0o600); err != nil {
		b.Fatal(err)
	}
	params, err := json.Marshal(SpeechRequest{
		Path:     path,
		Endpoint: srv.URL + "/v1",
		Model:    "whisper-1",
		Key:      "sk-bench",
		Language: "en",
	})
	if err != nil {
		b.Fatal(err)
	}
	c := &Calls{HTTP: srv.Client()}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out := c.Call("bench-asr", MethodTranscribe, params)
		if len(out) == 0 {
			b.Fatal("empty reply")
		}
	}
}

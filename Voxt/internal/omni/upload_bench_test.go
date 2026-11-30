package omni

import (
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

func uploadBenchmarkPCM(seconds int) []byte {
	pcm := asr.Silence(time.Duration(seconds) * time.Second)
	for i := range pcm {
		pcm[i] = byte(i)
	}
	return pcm
}

func BenchmarkFinalMultipart(b *testing.B) {
	for _, seconds := range []int{1, 2, 5, 10, 16, 17, 30, 120, 600} {
		b.Run(fmt.Sprintf("audio_%ds", seconds), func(b *testing.B) {
			pcm := uploadBenchmarkPCM(seconds)
			request := finalRequest{pcm: pcm, language: "zh", maxTokens: 2048}
			b.ReportAllocs()
			b.ResetTimer()
			for b.Loop() {
				body, contentType := request.body("qwen3-asr")
				if body.Len() <= len(pcm) || contentType == "" {
					b.Fatal("missing WAV or multipart metadata")
				}
			}
		})
	}
}

func BenchmarkFinalMultipartHTTP(b *testing.B) {
	httpServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, request *http.Request) {
		read, err := io.Copy(io.Discard, request.Body)
		if err != nil || read != request.ContentLength || len(request.TransferEncoding) != 0 {
			http.Error(w, "invalid upload", http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"type\":\"transcript.text.done\",\"text\":\"received\",\"generation_metadata\":{\"generated_token_count\":1,\"language\":\"en\",\"finish_reason\":\"stop\"}}\n\ndata: [DONE]\n\n")
	}))
	defer httpServer.Close()
	defer loopback.CloseIdleConnections()
	address := httpServer.Listener.Addr().(*net.TCPAddr)
	runtime := NewRuntime(Config{})
	defer runtime.Close()
	lease := &lease{
		s: &server{rt: runtime, spec: Spec{ID: "benchmark"}},
		p: &process{ep: endpoint{host: "127.0.0.1", port: address.Port, model: "benchmark"}},
	}
	for _, seconds := range []int{1, 2, 5, 10, 16, 17, 30, 120, 600} {
		b.Run(fmt.Sprintf("audio_%ds", seconds), func(b *testing.B) {
			pcm := uploadBenchmarkPCM(seconds)
			request := finalRequest{pcm: pcm, language: "zh", maxTokens: 2048}
			if _, err := transcribe(context.Background(), lease, request, 5*time.Second); err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			b.SetBytes(int64(len(pcm)))
			b.ResetTimer()
			for b.Loop() {
				result, err := transcribe(context.Background(), lease, request, 5*time.Second)
				if err != nil || result.text != "received" || result.tokens != 1 {
					b.Fatalf("upload result %+v, error %v", result, err)
				}
			}
		})
	}
}

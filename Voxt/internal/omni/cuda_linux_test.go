//go:build linux

package omni

import (
	"context"
	"encoding/binary"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

// TestLinuxCUDARuntimeE2E runs Voxt's real omni.Runtime against the Linux CUDA
// server (qwen3_asr_server + silero_vad_server) on the local NVIDIA GPU.
// Enable with VOXTNEW_LINUX_CUDA_E2E=1.
func TestLinuxCUDARuntimeE2E(t *testing.T) {
	if os.Getenv("VOXTNEW_LINUX_CUDA_E2E") == "" {
		t.Skip("set VOXTNEW_LINUX_CUDA_E2E=1 to run live CUDA server E2E test")
	}
	bin := os.Getenv(EnvRuntime)
	if bin == "" {
		bin = filepath.Join("..", "..", "cuda-runtime", "bin", "qwen3_asr_server")
	}
	if fi, err := os.Stat(bin); err == nil && fi.IsDir() {
		bin = filepath.Join(bin, ServerBinary)
	}
	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatal(err)
	}
	hub := filepath.Join(home, ".config", "SGLang Omni", "models")
	vadDir := filepath.Join(hub, "models--mlx-community--silero-vad-v6", "snapshots", "2ebf4a5e10726a2e78ddd4d70eedfb6f1c33eb06")
	asrDir := filepath.Join(hub, "models--Qwen--Qwen3-ASR-0.6B", "snapshots", "5eb144179a02acc5e5ba31e748d22b0cf3e303b0")

	pcm := readWAVPCM16(t, filepath.Join("..", "..", "testdata", "speech", "sample-zh-en.wav"))

	rt := NewRuntime(Config{
		Binary:       bin,
		StartTimeout: 120 * time.Second,
		IdleTimeout:  2 * time.Minute,
		Log:          func(level, msg string) { t.Logf("[%s] %s", level, msg) },
	})
	defer rt.Close()

	// 1. Test Silero VAD offline + streaming.
	vadModel, err := NewVAD(rt, vadDir)
	if err != nil {
		t.Fatalf("NewVAD: %v", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()
	segs, err := vadModel.Speech(ctx, pcm, 16000)
	if err != nil {
		t.Fatalf("VAD.Speech: %v", err)
	}
	t.Logf("VAD segments: %+v", segs)
	if len(segs) == 0 {
		t.Fatalf("expected at least 1 speech segment in sample-zh-en.wav")
	}
	vstream, err := vadModel.Open(ctx)
	if err != nil {
		t.Fatalf("VAD.Open: %v", err)
	}
	probs, err := vstream.Feed(pcm[:min(len(pcm), 16000*2)])
	vstream.Close()
	if err != nil {
		t.Fatalf("VAD stream Feed: %v", err)
	}
	t.Logf("VAD stream returned %d probabilities (first=%0.3f)", len(probs), probs[0])

	// 2. Test Qwen3-ASR 0.6B on CUDA (File Final + Realtime Stream).
	asrModel, err := NewASR(rt, ASRFast, asrDir)
	if err != nil {
		t.Fatalf("NewASR: %v", err)
	}
	asrModel = asrModel.WithVAD(vadModel)

	res, err := asrModel.Transcribe(ctx, asr.FileRequest{Audio: pcm, Format: "pcm", SampleRate: 16000})
	if err != nil {
		t.Fatalf("ASR.Transcribe: %v", err)
	}
	t.Logf("Final transcription (%v, lang=%q): %q", res.Latency, res.Lang, res.Text)
	if strings.TrimSpace(res.Text) == "" {
		t.Fatal("empty final transcription")
	}

	stream, err := asrModel.Open(ctx, asr.StreamRequest{SampleRate: 16000})
	if err != nil {
		t.Fatalf("ASR.Open: %v", err)
	}
	for off := 0; off < len(pcm); off += 3200 {
		end := min(off+3200, len(pcm))
		if err := stream.Send(pcm[off:end]); err != nil {
			t.Fatalf("stream.Send: %v", err)
		}
	}
	if err := stream.Finish(); err != nil {
		t.Fatalf("stream.Finish: %v", err)
	}
	var gotFinal string
	for ev := range stream.Events() {
		if ev.Kind == asr.EventError {
			t.Fatalf("stream error: %v", ev.Err)
		}
		if ev.Kind == asr.EventFinal {
			gotFinal = ev.Text
		}
	}
	t.Logf("Stream final transcription: %q", gotFinal)
	if strings.TrimSpace(gotFinal) == "" {
		t.Fatal("empty stream final transcription")
	}
}

func readWAVPCM16(t *testing.T, path string) []byte {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	// Walk RIFF chunks to find "data".
	if len(raw) < 12 || string(raw[0:4]) != "RIFF" {
		t.Fatalf("not a WAV file: %s", path)
	}
	for off := 12; off+8 <= len(raw); {
		id := string(raw[off : off+4])
		size := int(binary.LittleEndian.Uint32(raw[off+4 : off+8]))
		off += 8
		if id == "data" && off+size <= len(raw) {
			return raw[off : off+size]
		}
		off += size
		if size%2 == 1 {
			off++
		}
	}
	t.Fatalf("no data chunk in %s", path)
	return nil
}

package omni

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni/omnitest"
)

func cpuBinSuffix() string {
	if runtime.GOOS == "windows" {
		return ".exe"
	}
	return ""
}

func TestLocateCPURuntime(t *testing.T) {
	dir := t.TempDir()
	omniDir := filepath.Join(dir, "VoxtNew.app", "Contents", "Resources", "omni")
	cpuBin := filepath.Join(omniDir, CPUBinary+cpuBinSuffix())
	if err := os.MkdirAll(filepath.Dir(cpuBin), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(cpuBin, []byte("cpu"), 0o755); err != nil {
		t.Fatal(err)
	}

	exe := filepath.Join(dir, "VoxtNew.app", "Contents", "MacOS", "VoxtNew")
	t.Setenv(EnvRuntime, "")
	if got, err := Locate(exe); err != nil || got != cpuBin {
		t.Fatalf("CPU-only bundle Locate = %q, %v; want %q", got, err, cpuBin)
	}

	t.Setenv(EnvRuntime, omniDir)
	if got, err := Locate(""); err != nil || got != cpuBin {
		t.Fatalf("CPU-only env Locate = %q, %v; want %q", got, err, cpuBin)
	}

	// qwen3_asr_server takes precedence when both servers exist side-by-side.
	qwenBin := filepath.Join(omniDir, ServerBinary+cpuBinSuffix())
	if err := os.WriteFile(qwenBin, []byte("gpu"), 0o755); err != nil {
		t.Fatal(err)
	}
	if got, err := Locate(""); err != nil || got != qwenBin {
		t.Fatalf("mixed runtime Locate = %q, %v; want %q", got, err, qwenBin)
	}
}

func TestCPUBinaryServesSileroVAD(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	binDir := t.TempDir()
	cpuName := filepath.Base(CPUBinary) + cpuBinSuffix()
	cpuBin := filepath.Join(binDir, cpuName)
	if err := os.Link(exe, cpuBin); err != nil {
		t.Fatal(err)
	}

	f := newFake(t, omnitest.Opts{}, func(c *Config) {
		c.Binary = cpuBin
	})
	v, err := NewVAD(f.rt, f.model(VADSilero))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := v.Speech(t.Context(), tone(time.Second, 0.3), 16000); err != nil {
		t.Fatal(err)
	}
	want := filepath.Base(CPUBinary)
	launches := f.records("launch")
	if len(launches) != 1 || launches[0].Binary != want {
		t.Fatalf("launches = %+v, want single launch of %s", launches, want)
	}
	if !strings.Contains(strings.Join(launches[0].Args, " "), "--model-kind "+kindSileroVAD) {
		t.Fatalf("launch args %v do not contain --model-kind %s", launches[0].Args, kindSileroVAD)
	}
}

func TestCPUBinaryRejectsUnsupportedModels(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	binDir := t.TempDir()
	cpuBin := filepath.Join(binDir, filepath.Base(CPUBinary)+cpuBinSuffix())
	if err := os.Link(exe, cpuBin); err != nil {
		t.Fatal(err)
	}

	f := newFake(t, omnitest.Opts{}, func(c *Config) {
		c.Binary = cpuBin
	})
	a := f.asr(t, ASRWhisperTurbo)
	if _, err := a.Transcribe(t.Context(), asr.FileRequest{Audio: tone(time.Second, 0.3), Format: "pcm", Lang: "zh-Hans"}); err == nil || !strings.Contains(err.Error(), "whisper_server") {
		t.Fatalf("expected missing whisper_server error, got %v", err)
	}
}

func TestServedByCPU(t *testing.T) {
	for _, tc := range []struct {
		bin  string
		kind string
		want bool
	}{
		{"cpu_asr_server", kindSileroVAD, true},
		{"cpu_asr_server.exe", kindXASR, true},
		{"cpu_asr_server", kindWhisper, false},
		{"qwen3_asr_server", kindXASR, false},
	} {
		if got := servedByCPU(tc.bin, tc.kind); got != tc.want {
			t.Errorf("servedByCPU(%q, %q) = %v, want %v", tc.bin, tc.kind, got, tc.want)
		}
	}
}

func linkFakeBinaries(t *testing.T, rels ...string) string {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	omniDir := t.TempDir()
	for _, rel := range rels {
		dst := filepath.Join(omniDir, rel+cpuBinSuffix())
		if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.Link(exe, dst); err != nil {
			t.Fatal(err)
		}
	}
	return filepath.Join(omniDir, ServerBinary+cpuBinSuffix())
}

func TestXASRUsesCPUBinary(t *testing.T) {
	qwenBin := linkFakeBinaries(t, ServerBinary, CPUBinary)

	f := newFake(t, omnitest.Opts{Text: "你好 world"}, func(c *Config) {
		c.Binary = qwenBin
	})
	a := f.asr(t, ASRXASR)
	res, err := a.Transcribe(t.Context(), asr.FileRequest{Audio: tone(time.Second, 0.3), Format: "pcm", Lang: "zh-Hans"})
	if err != nil {
		t.Fatal(err)
	}
	if res.Text != "你好 world" {
		t.Fatalf("text = %q, want %q", res.Text, "你好 world")
	}
	launches := f.records("launch")
	if len(launches) != 1 || launches[0].Binary != filepath.Base(CPUBinary) {
		t.Fatalf("launches = %+v, want single launch of %s", launches, filepath.Base(CPUBinary))
	}
	if !strings.Contains(strings.Join(launches[0].Args, " "), "--model-kind "+kindXASR) {
		t.Fatalf("launch args %v do not contain --model-kind %s", launches[0].Args, kindXASR)
	}
}

func TestSileroFallsBackToCPUOnNoGPU(t *testing.T) {
	qwenBin := linkFakeBinaries(t, ServerBinary, filepath.Join("bin", "silero_vad_server"), CPUBinary)

	f := newFake(t, omnitest.Opts{NoGPUBinaries: []string{"silero_vad_server"}}, func(c *Config) {
		c.Binary = qwenBin
	})
	v, err := NewVAD(f.rt, f.model(VADSilero))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := v.Speech(t.Context(), tone(time.Second, 0.3), 16000); err != nil {
		t.Fatal(err)
	}
	launches := f.records("launch")
	if len(launches) != 2 || launches[0].Binary != "silero_vad_server" || launches[1].Binary != filepath.Base(CPUBinary) {
		t.Fatalf("launches = %+v, want silero_vad_server then %s", launches, filepath.Base(CPUBinary))
	}
	if !f.logged("falling back to " + filepath.Base(CPUBinary)) {
		t.Fatalf("expected CPU fallback log in %v", f.out)
	}
}

package omni

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni/omnitest"
)

func TestPlatformEnvKernelCache(t *testing.T) {
	cache := t.TempDir()
	t.Setenv("LocalAppData", cache)
	bin := t.TempDir()
	if err := os.WriteFile(filepath.Join(bin, "mlx.dll"), []byte("one build"), 0o644); err != nil {
		t.Fatal(err)
	}
	server := filepath.Join(bin, "qwen3_asr_server.exe")
	env := platformEnv(nil, server)
	root := filepath.Join(cache, "Voxt", "mlx-kernels") + string(filepath.Separator)
	if len(env) != 1 || !strings.HasPrefix(env[0], "MLX_PTX_CACHE_DIR="+root) {
		t.Fatalf("env %q", env)
	}
	current := strings.TrimPrefix(env[0], "MLX_PTX_CACHE_DIR=")
	install := strings.SplitN(filepath.Base(current), "-", 2)[0]
	older := filepath.Join(root, install+"-older-build")
	other := filepath.Join(root, "0badc0de-another-install")
	for _, d := range []string{older, other} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if env := platformEnv(nil, server); len(env) != 1 || env[0] != "MLX_PTX_CACHE_DIR="+current {
		t.Fatalf("same build, env %q", env)
	}
	if _, err := os.Stat(older); !os.IsNotExist(err) {
		t.Errorf("an older build's kernels kept: %v", err)
	}
	if _, err := os.Stat(other); err != nil {
		t.Errorf("another install's kernels removed: %v", err)
	}
	if env := platformEnv([]string{"mlx_ptx_cache_dir=C:\\mine"}, bin); env != nil {
		t.Errorf("overrode the user's folder: %q", env)
	}
}

// TestWindowsCUDALibraries: an MLX server is told of the folder of the
// downloaded libraries once it is there.
func TestWindowsCUDALibraries(t *testing.T) {
	folder := t.TempDir()
	if env := cudaEnv(folder); len(env) != 1 || env[0] != "MLX_CUDA_BIN_DIR="+shortPath(folder) {
		t.Errorf("env %q", env)
	}
	if env := cudaEnv(filepath.Join(folder, "gone")); env != nil {
		t.Errorf("env %q without the folder", env)
	}
}

// TestLibraryFolder: the server of exported programs gets a temporary folder of
// its own, which is gone once it has exited, as is what an earlier Voxt left.
func TestLibraryFolder(t *testing.T) {
	cache := t.TempDir()
	t.Setenv("LocalAppData", cache)
	removeOldLibraries = sync.Once{}
	root := filepath.Join(cache, "Voxt", "executorch-libraries")
	if err := os.MkdirAll(filepath.Join(root, "left"), 0o755); err != nil {
		t.Fatal(err)
	}
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	server, err := os.ReadFile(exe)
	if err != nil {
		t.Fatal(err)
	}
	runtime := t.TempDir()
	for _, folder := range []string{"bin", "executorch"} {
		if err := os.Mkdir(filepath.Join(runtime, folder), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(runtime, folder, "qwen3_asr_server.exe"), server, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	f := newFake(t, omnitest.Opts{}, func(c *Config) { c.Binary = filepath.Join(runtime, "bin", "qwen3_asr_server.exe") })
	if err := os.WriteFile(filepath.Join(f.model(ASRFast), "decoder.ptd"), nil, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := f.asr(t, ASRFast).Transcribe(context.Background(), asr.FileRequest{Audio: tone(time.Second, 0.3), Format: "pcm", SampleRate: 16000}); err != nil {
		t.Fatal(err)
	}
	folders, err := os.ReadDir(root)
	if err != nil || len(folders) != 1 || folders[0].Name() == "left" {
		t.Fatalf("while the server runs: %v, %v", folders, err)
	}
	f.rt.mu.Lock()
	for _, s := range f.rt.servers {
		s.mu.Lock()
		if want := "TMP=" + shortPath(filepath.Join(root, folders[0].Name())); s.proc == nil || !slices.Contains(s.proc.cmd.Env, want) {
			t.Errorf("%s does not get %s", s.spec.ID, want)
		}
		s.mu.Unlock()
	}
	f.rt.mu.Unlock()
	f.rt.Close()
	if folders, err := os.ReadDir(root); err != nil || len(folders) != 0 {
		t.Errorf("after the server exited: %v, %v", folders, err)
	}
}

// TestShortPath: a folder named in a script the ANSI code page lacks
// reaches the servers as its ASCII 8.3 name.
func TestShortPath(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "\u0e01\u0e02")
	if err := os.Mkdir(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	skipNo83(t, dir)
	short := shortPath(dir)
	if !isASCII(short) || !sameFile(t, short, dir) {
		t.Errorf("shortPath(%q) = %q", dir, short)
	}
	// A one-character name under an already short folder: its 8.3 name is
	// longer than the path it replaces.
	base := t.TempDir()
	b16, _ := syscall.UTF16FromString(base)
	buf := make([]uint16, syscall.MAX_PATH)
	n, err := syscall.GetShortPathName(&b16[0], &buf[0], uint32(len(buf)))
	if err != nil || int(n) >= len(buf) {
		t.Fatal(err)
	}
	grown := filepath.Join(syscall.UTF16ToString(buf[:n]), "\u0e01")
	if err := os.Mkdir(grown, 0o755); err != nil {
		t.Fatal(err)
	}
	if short := shortPath(grown); !isASCII(short) || !sameFile(t, short, grown) {
		t.Errorf("shortPath(%q) = %q", grown, short)
	}
	if ascii := t.TempDir(); shortPath(ascii) != ascii {
		t.Errorf("an ASCII path changed: %q", shortPath(ascii))
	}
}

// TestLaunchNonASCIIModel: the launch passes the model folder's ASCII
// name.
func TestLaunchNonASCIIModel(t *testing.T) {
	f := newFake(t, omnitest.Opts{}, nil)
	dir := filepath.Join(t.TempDir(), "\u0e01", ASRFast)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	skipNo83(t, dir)
	a, err := NewASR(f.rt, ASRFast, dir)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := a.Transcribe(context.Background(), asr.FileRequest{Audio: tone(time.Second, 0.3), Format: "pcm", SampleRate: 16000}); err != nil {
		t.Fatal(err)
	}
	launches := f.records("launch")
	if len(launches) != 1 {
		t.Fatalf("%d launches", len(launches))
	}
	args := launches[0].Args
	for i, a := range args {
		if a == "--model-directory" && i+1 < len(args) {
			if got := args[i+1]; !isASCII(got) || !sameFile(t, got, dir) {
				t.Errorf("--model-directory %q", got)
			}
			return
		}
	}
	t.Errorf("no --model-directory in %q", args)
}

// skipNo83 skips a test on a volume that makes no 8.3 names (fsutil
// 8dot3name), where dir keeps its own.
func skipNo83(t *testing.T, dir string) {
	t.Helper()
	u, _ := syscall.UTF16FromString(dir)
	buf := make([]uint16, len(u))
	if n, err := syscall.GetShortPathName(&u[0], &buf[0], uint32(len(buf))); err != nil || syscall.UTF16ToString(buf[:n]) == dir {
		t.Skip("no 8.3 names on this volume")
	}
}

func isASCII(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] >= 0x80 {
			return false
		}
	}
	return true
}

func sameFile(t *testing.T, a, b string) bool {
	t.Helper()
	fa, err := os.Stat(a)
	if err != nil {
		return false
	}
	fb, err := os.Stat(b)
	return err == nil && os.SameFile(fa, fb)
}

// TestRunsOnWindows: Windows offers the speech recognition servers it
// builds, but for the Whisper checkpoints that need a language hint there.
func TestRunsOnWindows(t *testing.T) {
	for id, want := range map[string]bool{
		models.ASRAccurate: true, models.ASRFast: true, models.VADSilero: true,
		models.ASRParakeet: true, models.ASRSenseVoice: true, models.ASRCohere: true,
		models.ASRNemotron: true, models.ASRMoss: true, models.ASRWhisperTurbo: true,
		models.ASRWhisperLarge: false, models.ASRWhisperSmall: false,
		"llm.fast": true, // not omni's to say
	} {
		if got := Runs(id); got != want {
			t.Errorf("Runs(%s) = %v", id, got)
		}
	}
}

// TestServerNoConsoleWindow: a server starts without a console window
// (CREATE_NO_WINDOW): Voxt has no console, so each server opened one.
func TestServerNoConsoleWindow(t *testing.T) {
	f := newFake(t, omnitest.Opts{}, nil)
	a := f.asr(t, ASRFast)
	if _, err := a.Transcribe(context.Background(), asr.FileRequest{Audio: tone(time.Second, 0.3), Format: "pcm", SampleRate: 16000}); err != nil {
		t.Fatal(err)
	}
	f.rt.mu.Lock()
	defer f.rt.mu.Unlock()
	if len(f.rt.servers) == 0 {
		t.Fatal("no server")
	}
	for _, s := range f.rt.servers {
		s.mu.Lock()
		p := s.proc
		s.mu.Unlock()
		if p == nil {
			t.Fatalf("%s: no process", s.spec.ID)
		}
		if a := p.cmd.SysProcAttr; a == nil || a.CreationFlags&createNoWindow == 0 || !a.HideWindow {
			t.Errorf("%s: SysProcAttr %+v", s.spec.ID, a)
		}
	}
}

// TestSileroNoCUDAGraphs: Silero's server starts without CUDA graphs, whose
// memory grew with every recording it checked; a speech model's keeps them,
// which halve its time.
func TestSileroNoCUDAGraphs(t *testing.T) {
	f := newFake(t, omnitest.Opts{}, nil)
	pcm := tone(time.Second, 0.3)
	if _, err := f.asr(t, ASRFast).Transcribe(context.Background(), asr.FileRequest{Audio: pcm, Format: "pcm", SampleRate: 16000}); err != nil {
		t.Fatal(err)
	}
	v, err := NewVAD(f.rt, f.model(VADSilero))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := v.Speech(context.Background(), pcm, 16000); err != nil {
		t.Fatal(err)
	}
	f.rt.mu.Lock()
	defer f.rt.mu.Unlock()
	seen := map[string]bool{}
	for _, s := range f.rt.servers {
		s.mu.Lock()
		p := s.proc
		s.mu.Unlock()
		if p == nil {
			t.Fatalf("%s: no process", s.spec.ID)
		}
		seen[s.spec.ID] = true
		off := slices.Contains(p.cmd.Env, "MLX_USE_CUDA_GRAPHS=0")
		if want := s.spec.ID == VADSilero; off != want {
			t.Errorf("%s: CUDA graphs off %v, want %v", s.spec.ID, off, want)
		}
	}
	if !seen[VADSilero] || !seen[ASRFast] {
		t.Fatalf("servers %v", seen)
	}
}

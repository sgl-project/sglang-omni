package omni

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestLinuxKernelCache: MLX's compiled kernels go to Voxt's cache folder,
// another one for each build of the runtime.
func TestLinuxKernelCache(t *testing.T) {
	cache := t.TempDir()
	t.Setenv("XDG_CACHE_HOME", cache)
	bin := t.TempDir()
	server := filepath.Join(bin, "qwen3_asr_server")
	write := func(build string) string {
		if err := os.WriteFile(filepath.Join(bin, "libmlx.so"), []byte(build), 0o644); err != nil {
			t.Fatal(err)
		}
		env := platformEnv(nil, server)
		if len(env) != 1 || !strings.HasPrefix(env[0], "MLX_PTX_CACHE_DIR="+filepath.Join(cache, "Voxt", "mlx-kernels")) {
			t.Fatalf("env %q", env)
		}
		return strings.TrimPrefix(env[0], "MLX_PTX_CACHE_DIR=")
	}
	first := write("one build")
	second := write("another build")
	if first == second {
		t.Errorf("two builds share %q", first)
	}
	if _, err := os.Stat(first); !os.IsNotExist(err) {
		t.Errorf("the older build's kernels kept: %v", err)
	}
	if env := platformEnv([]string{"MLX_PTX_CACHE_DIR=/mine"}, server); env != nil {
		t.Errorf("overrode the user's folder: %q", env)
	}
}

// TestLinuxCUDALibraries: an MLX server finds the downloaded libraries, before
// the user's own folders, and an ExecuTorch server is not told of them.
func TestLinuxCUDALibraries(t *testing.T) {
	folder := t.TempDir()
	t.Setenv("LD_LIBRARY_PATH", "/mine")
	runtime, weights, programs := t.TempDir(), t.TempDir(), t.TempDir()
	for _, path := range []string{
		filepath.Join(runtime, "bin", "qwen3_asr_server"), filepath.Join(runtime, "executorch", "qwen3_asr_server"), filepath.Join(programs, "decoder.ptd"),
	} {
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte("#!/bin/sh\necho \"libraries $LD_LIBRARY_PATH\" >&2\n"), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	spec, _ := Lookup(ASRFast)
	for _, c := range []struct{ cuda, dir, want string }{
		{folder, weights, folder + ":/mine"},
		{filepath.Join(folder, "gone"), weights, "/mine"},
		{folder, programs, "/mine"},
	} {
		p, _, err := spawn(Config{Binary: filepath.Join(runtime, "bin", "qwen3_asr_server"), CUDA: c.cuda, Log: func(string, string) {}}, spec, c.dir, "", false)
		if err != nil {
			t.Fatal(err)
		}
		<-p.exited
		if got := p.tail.String(); !strings.Contains(got, "libraries "+c.want+"\n") && !strings.HasSuffix(got, "libraries "+c.want) {
			t.Errorf("%+v: %q", c, got)
		}
	}
}

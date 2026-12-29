package main

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestBundledMLXManifest(t *testing.T) {
	dir := t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "omni"), 0700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "omni", "voxt-runtime.json")
	const raw = `{"Platform":"windows","Backend":"CUDA","MLX":"0123456789abcdef0123456789abcdef01234567","Models":[{"ID":"asr.a","Available":true},{"ID":"asr.a","Available":true},{"ID":"asr.b","Available":false},{"ID":"vad.c","Available":true},{"ID":"unrelated","Available":true}]}`
	write := func(data string) bundledBuild {
		t.Helper()
		if err := os.WriteFile(path, []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
		return readBundledMLX(dir)
	}
	if readBundledMLX(dir).commit != "" {
		t.Fatal("missing manifest")
	}
	info := write(raw)
	if info != (bundledBuild{"0123456789ab", "CUDA", 1, 1}) {
		t.Fatal(info)
	}
	if !strings.Contains(info.detail(i18n.NewTranslator("zh-Hans")), "支持 2 个模型") {
		t.Fatal("missing localized model count")
	}
	for _, s := range []string{"{", strings.Replace(raw, "windows", "darwin", 1), strings.Replace(raw, "CUDA", "title", 1), strings.Replace(raw, "abcdef", "ghijkl", 1), raw + strings.Repeat(" ", 256<<10)} {
		if b := write(s); b.detail(i18n.NewTranslator("en")) != "" {
			t.Fatal("untrusted or oversized manifest")
		}
	}
}

func TestBundledMLXAboutOffline(t *testing.T) {
	prev := bundledMLX
	t.Cleanup(func() { bundledMLX = prev })
	bundledMLX = func() bundledBuild { return bundledBuild{"0123456789ab", "CUDA", 12, 1} }
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400)
	a.navigate("/settings/about")
	frames(tt)
	if !has(tt, "MLX in this installation") || !has(tt, "0123456789ab · CUDA · Supports 13 models (12 for transcription, 1 for speech detection).") || !has(tt, "Show changes") {
		t.Fatalf("expected the packaged build before enabling GitHub: %q", firstTexts(tt))
	}
}

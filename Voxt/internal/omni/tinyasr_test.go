package omni

import (
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni/omnitest"
)

func TestTinyASRUsesDedicatedServerAndContext(t *testing.T) {
	tinyRel := filepath.Join("bin", "tinyasr_server")
	qwenBin := linkFakeBinaries(t, ServerBinary, tinyRel)

	f := newFake(t, omnitest.Opts{Text: "你好 TinyASR"}, func(c *Config) {
		c.Binary = qwenBin
	})
	a := f.asr(t, ASRTinyASR)
	res, err := a.Transcribe(t.Context(), asr.FileRequest{
		Audio:  tone(time.Second, 0.3),
		Format: "pcm",
		Lang:   "zh-Hans",
		Hints:  []string{"TinyASR", "Voxt"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Text != "你好 TinyASR" {
		t.Fatalf("text = %q, want %q", res.Text, "你好 TinyASR")
	}
	launches := f.records("launch")
	if len(launches) != 1 || launches[0].Binary != "tinyasr_server" {
		t.Fatalf("launches = %+v, want single launch of tinyasr_server", launches)
	}
	if !strings.Contains(strings.Join(launches[0].Args, " "), "--model-kind "+kindTinyASR) {
		t.Fatalf("launch args %v do not contain --model-kind %s", launches[0].Args, kindTinyASR)
	}
	finals := f.records("final")
	if len(finals) != 1 || !strings.Contains(finals[0].Fields["prompt"], "TinyASR") {
		t.Fatalf("finals = %+v, want prompt containing TinyASR", finals)
	}
}

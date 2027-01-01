package meeting

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni/omnitest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

func TestMain(m *testing.M) {
	if omnitest.Enabled() {
		omnitest.Main()
	}
	os.Exit(m.Run())
}

func TestMeetingTrackDoesNotWriteContextEcho(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	prompt := "园艺介绍包括土壤、花卉、浇水、施肥和修剪。"
	rt := omni.NewRuntime(omni.Config{Binary: exe, Env: omnitest.Env(omnitest.Opts{Text: prompt, NoPromptText: " "}), StartTimeout: 10 * time.Second})
	defer rt.Close()
	a, err := omni.NewASR(rt, omni.ASRAccurate, t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	db, err := sqlitestore.Open(context.Background(), filepath.Join(t.TempDir(), "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	m := NewManager(Config{Store: db.Meetings()})
	tr := &trackTranscriber{mgr: m, src: SourceMic, file: a, fileReq: asr.FileRequest{Lang: "zh", Prompt: prompt}}
	tr.transcribeFile(context.Background(), Utterance{PCM: make([]byte, 16000*2), End: 2 * time.Second})
	m.segWrites.Wait()
	if segments := m.Current().Segments; len(segments) != 0 {
		t.Fatalf("meeting segments = %+v", segments)
	}
}

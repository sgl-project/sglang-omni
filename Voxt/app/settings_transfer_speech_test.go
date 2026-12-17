package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"unicode"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/transfer"
)

// Opt-in: use a disposable clone of the two local models and a prerecorded
// Mandarin fixture. Never register a shortcut, ask for microphone access,
// send text to a window or use a remote provider.
func TestSettingsTransferLocalSpeech(t *testing.T) {
	hub := os.Getenv("VOXT_SYNC_TEST_MODEL_CLONE")
	wav := os.Getenv("VOXT_SYNC_TEST_SAMPLE")
	if runtime.GOOS != "darwin" || hub == "" || wav == "" || os.Getenv("VOXTNEW_OMNI_RUNTIME") == "" {
		t.Skip("set VOXT_SYNC_TEST_MODEL_CLONE, VOXT_SYNC_TEST_SAMPLE and VOXTNEW_OMNI_RUNTIME to run local MLX")
	}
	dir := testDir(t)
	testHubs.Store(dir, hub)
	t.Cleanup(func() { testHubs.Delete(dir) })
	a, _, _ := newTestAppIn(t, dir)
	for _, id := range []string{models.ASRAccurate, models.VADSilero} {
		if a.models.Dir(id) == "" {
			t.Fatalf("missing %s in the test clone", id)
		}
	}
	ctx := t.Context()
	src, err := transfer.Read(ctx, a.transferPath())
	if err != nil {
		t.Fatal(err)
	}
	s := a.lib.settings.Get()
	s.Features.Transcribe.ASR = models.ASRAccurate
	s.Dictionary.SpeechContext = "简体中文，保留英文名称。"
	raw, err := json.Marshal(s)
	if err != nil {
		t.Fatal(err)
	}
	src.Docs[settings.Key] = string(raw)
	sections := []string{transfer.Models, transfer.Prompts}
	doc, err := transfer.Export(src, transfer.Source{Platform: "windows", Version: "2.2.0", Sections: sections})
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "windows.voxtsettings")
	if err := transfer.WriteFile(path, doc, []byte("synthetic-test-password")); err != nil {
		t.Fatal(err)
	}
	a.manageTransfer(settingsTransferIntent{Op: "open"})
	a.transferUI.config.Sections = sections
	a.importSettings(path, []byte("synthetic-test-password"), false)
	if a.transferUI.draft != nil && !a.transferUI.draft.valid {
		a.manageTransfer(settingsTransferIntent{Op: "remote-all"})
	}
	a.manageTransfer(settingsTransferIntent{Op: "confirm"})
	prefs := a.lib.settings.Get()
	id := prefs.Features.Transcribe.ASR
	if id != models.ASRAccurate || prefs.Dictionary.SpeechContext != s.Dictionary.SpeechContext || a.transferUI.warning {
		t.Fatal("model and speech context not applied", a.transferUI.status)
	}
	p, selected, err := a.local.ASR(ctx, id)
	if err != nil || selected.ID != id || selected.Remote {
		t.Fatal("requested local model was not selected", err)
	}
	file, ok := p.(asr.FileTranscriber)
	if !ok {
		t.Fatal("no local file transcriber")
	}
	audio, err := os.ReadFile(wav)
	if err != nil {
		t.Fatal(err)
	}
	pcm, rate, _, err := asr.ReadWAV(audio)
	if err != nil || rate != 16000 {
		t.Fatal("expected a 16 kHz test WAV", rate, err)
	}
	for _, stage := range []string{"initial", "warm"} {
		result, err := file.Transcribe(ctx, asr.FileRequest{Audio: pcm, Format: "pcm", Lang: "zh", Prompt: prefs.Dictionary.SpeechContext})
		if err != nil {
			t.Fatal(stage, err)
		}
		text := strings.TrimSpace(result.Text)
		if !strings.ContainsFunc(text, func(r rune) bool { return unicode.Is(unicode.Han, r) }) {
			t.Fatal("no Chinese text returned")
		}
		if ref := os.Getenv("VOXT_SYNC_TEST_REFERENCE"); ref != "" {
			want, err := os.ReadFile(ref)
			if err != nil {
				t.Fatal(err)
			}
			if strings.TrimSpace(string(want)) != text {
				t.Fatalf("%s differs from the exact speech reference", stage)
			}
			t.Logf("%s exact reference verified, including punctuation", stage)
		}
		t.Logf("%s %s returned %d characters, %s of audio", stage, id, utf8.RuneCountInString(text), result.Duration)
	}
}

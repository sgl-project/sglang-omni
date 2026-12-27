package omni

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestLookupMLX: the MLX weights of a model that also has exported programs run
// with that model's tuning, under their own id.
func TestLookupMLX(t *testing.T) {
	for _, id := range []string{ASRFast, ASRMoss} {
		programs, _ := Lookup(id)
		weights, ok := Lookup(id + ".mlx")
		if !ok || weights.ID != id+".mlx" || weights.Kind != programs.Kind || weights.Binary != programs.Binary || weights.ASR.Instruction != programs.ASR.Instruction {
			t.Errorf("%s on MLX: %+v", id, weights)
		}
	}
	if !Runs(ASRWhisperTurbo + ".mlx") {
		t.Error("Whisper Large v3 Turbo does not run on MLX")
	}
	if _, ok := Lookup("asr.none.mlx"); ok {
		t.Error("found a model that is not there")
	}
}

// TestExportedServer: a model folder with exported programs runs on the
// ExecuTorch server of its kind, one with weights on MLX's, and Silero on the
// ExecuTorch one where the runtime has it.
func TestExportedServer(t *testing.T) {
	runtime := t.TempDir()
	binary := filepath.Join(runtime, "bin", "qwen3_asr_server")
	programs, program, weights := t.TempDir(), t.TempDir(), t.TempDir()
	touch := func(path string) {
		t.Helper()
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, nil, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	touch(filepath.Join(programs, "decoder.ptd"))
	touch(filepath.Join(program, "model.ptd"))
	touch(filepath.Join(weights, "model.safetensors"))
	spec := func(id string) Spec { s, _ := Lookup(id); return s }
	if got := exportedServer(binary, spec(ASRFast), programs); got != "" {
		t.Errorf("a runtime without ExecuTorch servers runs %s", got)
	}
	if _, _, err := spawn(Config{Binary: binary}, spec(ASRFast), programs, "", false); err == nil || !strings.Contains(err.Error(), "exported programs") {
		t.Errorf("exported programs without their server: %v", err)
	}
	for _, name := range []string{"qwen3_asr_server", "moss_transcribe_diarize_server", "silero_vad_server", "whisper_server", "parakeet_server", "sensevoice_server", "cohere_transcribe_server", "nemotron_asr_server"} {
		touch(filepath.Join(runtime, "executorch", name))
	}
	for _, c := range []struct{ id, dir, want string }{
		{ASRFast, programs, "qwen3_asr_server"},
		{ASRAccurate, programs, "qwen3_asr_server"},
		{ASRMoss, programs, "moss_transcribe_diarize_server"},
		{ASRWhisperTurbo, program, "whisper_server"},
		{ASRParakeet, program, "parakeet_server"},
		{ASRSenseVoice, program, "sensevoice_server"},
		{ASRCohere, program, "cohere_transcribe_server"},
		{ASRNemotron, program, "nemotron_asr_server"},
		{VADSilero, weights, "silero_vad_server"},
		{ASRFast, weights, ""},
		{ASRMoss, weights, ""},
		{ASRParakeet, weights, ""},
	} {
		want := ""
		if c.want != "" {
			want = filepath.Join(runtime, "executorch", c.want)
		}
		if got := exportedServer(binary, spec(c.id), c.dir); got != want {
			t.Errorf("%s in %s runs on %q, want %q", c.id, c.dir, got, want)
		}
	}
}

package models

import (
	"slices"
	"testing"
)

// TestWithExported: Windows and Linux get the ExecuTorch programs of their own
// system and the weights both share, under the ids that settings keep, and after
// them the MLX weights of every speech model as the other backend; Macs keep
// the MLX weights.
func TestWithExported(t *testing.T) {
	replaced := []string{ASRAccurate, ASRFast, ASRMoss, ASRWhisperTurbo, ASRParakeet, ASRSenseVoice, ASRCohere, ASRNemotron}
	for _, m := range withExported(macCatalog, "darwin") {
		if m.Repo == exportedRepo || m.Backend != "" {
			t.Errorf("a Mac gets %s with backend %q", m.ID, m.Backend)
		}
	}
	for _, system := range []string{"windows", "linux"} {
		got := withExported(macCatalog, system)
		byID := map[string]Model{}
		for _, m := range got {
			if _, twice := byID[m.ID]; twice {
				t.Errorf("%s: two models %s", system, m.ID)
			}
			byID[m.ID] = m
		}
		for _, before := range macCatalog {
			id := before.ID
			if slices.Contains(replaced, id) {
				id += ".mlx"
			}
			m := byID[id]
			if before.Kind != ASR || before.Runtime != Omni {
				if m.Repo != before.Repo || m.Backend != "" || m.Retired != before.Retired {
					t.Errorf("%s: %s changed to %+v", system, before.ID, m)
				}
				continue
			}
			if m.Backend != BackendMLX || m.Default || m.Retired || Current(m.ID) != before.ID || m.Name != before.Name+" MLX" ||
				m.Repo != before.Repo || m.Revision != before.Revision || m.Draft != before.Draft || !slices.Equal(m.Needs, before.Needs) {
				t.Errorf("%s: %+v is not %s on MLX", system, m, before.ID)
			}
		}
		if len(got) != len(macCatalog)+len(replaced) {
			t.Errorf("%s: %d models", system, len(got))
		}
		revisions := map[string]bool{}
		for _, before := range macCatalog {
			if !slices.Contains(replaced, before.ID) {
				continue
			}
			m := byID[before.ID]
			if m.Backend != BackendExecuTorch || m.Kind != ASR || m.Runtime != Omni || m.Family != before.Family || m.Default != before.Default || !slices.Equal(m.Needs, []string{VADSilero}) {
				t.Errorf("%s: %s changed to %+v", system, before.ID, m)
			}
			if m.Draft != "" {
				t.Errorf("%s: %s offers the draft that its programs include", system, m.ID)
			}
			if len(m.Revision) != 40 || m.Repo != exportedRepo || revisions[m.Revision] {
				t.Errorf("%s: %s is %s at %q", system, m.ID, m.Repo, m.Revision)
			}
			revisions[m.Revision] = true
			var paths []string
			for _, f := range m.Files {
				paths = append(paths, f.Path)
				if f.Size <= 0 || len(f.SHA256) != 64 {
					t.Errorf("%s: %s: %+v", system, m.ID, f)
				}
			}
			want := map[string][]string{
				ASRAccurate:     {"decoder.ptd", "encoder.ptd", system + "/decoder.pte", system + "/encoder.pte", "tokenizer.json"},
				ASRFast:         {"decoder.ptd", "encoder.ptd", system + "/decoder.pte", system + "/encoder.pte", "tokenizer.json"},
				ASRMoss:         {"decoder.ptd", "encoder.ptd", system + "/decoder.pte", system + "/encoder.pte", "processor_config.json", "tokenizer.json"},
				ASRWhisperTurbo: {"model.ptd", system + "/model.pte", "generation_config.json", "merges.txt", "tokenizer_config.json", "vocab.json"},
				ASRParakeet:     {"model.ptd", system + "/model.pte"},
				ASRSenseVoice:   {"model.ptd", system + "/model.pte", "chn_jpn_yue_eng_ko_spectok.bpe.model"},
				ASRCohere:       {"model.ptd", system + "/model.pte", "tokenizer.model", "tokenizer_config.json"},
				ASRNemotron:     {"model.ptd", system + "/model.pte"},
			}[m.ID]
			want = append(want, "settings.json")
			slices.Sort(want)
			if slices.Sort(paths); !slices.Equal(paths, want) {
				t.Errorf("%s: %s has %v, want %v", system, m.ID, paths, want)
			}
		}
	}
}

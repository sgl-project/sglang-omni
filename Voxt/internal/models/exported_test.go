package models

import (
	"slices"
	"testing"
)

// TestWithExported: Windows and Linux get the ExecuTorch programs of their own
// system and the weights both share, under the ids that settings keep, and the
// MLX weights only to delete them, as those of Qwen3-ASR 1.7B (6bit) and the
// drafts, which the programs include; Macs keep the MLX weights.
func TestWithExported(t *testing.T) {
	replaced := []string{ASRAccurate, ASRFast, ASRMoss, ASRWhisperTurbo, ASRParakeet, ASRSenseVoice, ASRCohere, ASRNemotron}
	for _, m := range withExported(macCatalog, "darwin") {
		if m.Repo == exportedRepo {
			t.Errorf("a Mac gets %s", m.Repo)
		}
	}
	for _, system := range []string{"windows", "linux"} {
		got := withExported(macCatalog, system)
		for i, m := range got[len(macCatalog):] {
			before := macCatalog[slices.IndexFunc(macCatalog, func(m Model) bool { return m.ID == replaced[i] })]
			if m.ID != before.ID+".mlx" || m.Repo != before.Repo || !m.Retired || m.Default {
				t.Errorf("%s: %+v is not %s retired", system, m, before.ID)
			}
		}
		if len(got) != len(macCatalog)+len(replaced) {
			t.Errorf("%s: %d models", system, len(got))
		}
		for _, m := range got {
			i := slices.IndexFunc(got, func(d Model) bool { return d.ID == m.Draft })
			if i >= 0 && got[i].Retired != m.Retired {
				t.Errorf("%s: %s and its draft are not retired together", system, m.ID)
			}
			if m.ID == ASRQwen6bit && !m.Retired {
				t.Errorf("%s: %s is offered beside the programs of the same weights", system, m.ID)
			}
		}
		revisions := map[string]bool{}
		for i, m := range got[:len(macCatalog)] {
			before := macCatalog[i]
			if !slices.Contains(replaced, m.ID) {
				if m.Repo != before.Repo {
					t.Errorf("%s: %s has %s", system, m.ID, m.Repo)
				}
				continue
			}
			if m.ID != before.ID || m.Kind != ASR || m.Runtime != Omni || m.Family != before.Family || m.Default != before.Default || !slices.Equal(m.Needs, []string{VADSilero}) {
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

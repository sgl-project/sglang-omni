package models

import (
	"slices"
	"testing"
)

// TestWithExported: Windows and Linux get the ExecuTorch programs of their own
// system and the weights both share, under the ids that settings keep, and the
// MLX weights only to delete them; Macs keep the MLX weights. A draft that a
// model of MLX weights still uses can be downloaded (RTX 20 cards cannot run the
// programs).
func TestWithExported(t *testing.T) {
	replaced := []string{ASRAccurate, ASRFast, ASRMoss}
	for _, m := range withExported(macCatalog, "darwin") {
		if m.Repo == exportedRepo {
			t.Errorf("a Mac gets %s", m.Repo)
		}
	}
	for _, system := range []string{"windows", "linux"} {
		got := withExported(macCatalog, system)
		for i, m := range got[len(macCatalog):] {
			before := macCatalog[slices.IndexFunc(macCatalog, func(m Model) bool { return m.ID == replaced[i] })]
			draft := got[slices.IndexFunc(got, func(m Model) bool { return m.ID == before.Draft })]
			if m.ID != before.ID+".mlx" || m.Repo != before.Repo || !m.Retired || m.Default || draft.Retired != (draft.ID != ASRAccurateDraft) {
				t.Errorf("%s: %+v is not %s retired", system, m, before.ID)
			}
		}
		if len(got) != len(macCatalog)+len(replaced) {
			t.Errorf("%s: %d models", system, len(got))
		}
		for _, m := range got {
			if i := slices.IndexFunc(got, func(d Model) bool { return d.ID == m.Draft }); !m.Retired && i >= 0 && got[i].Retired {
				t.Errorf("%s: the draft of %s is retired", system, m.ID)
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
			if m.ID != before.ID || m.Kind != ASR || m.Runtime != Omni || m.Family != before.Family || m.Default != before.Default || !slices.Equal(m.Needs, before.Needs) {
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
			want := []string{"decoder.ptd", "encoder.ptd", system + "/decoder.pte", system + "/encoder.pte"}
			if m.ID == ASRMoss {
				want = append(want, "processor_config.json")
			}
			want = append(want, "settings.json", "tokenizer.json")
			slices.Sort(want)
			if slices.Sort(paths); !slices.Equal(paths, want) {
				t.Errorf("%s: %s has %v, want %v", system, m.ID, paths, want)
			}
		}
	}
}

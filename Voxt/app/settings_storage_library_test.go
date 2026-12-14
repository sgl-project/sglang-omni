package main

import (
	"context"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

// Terms from another library come in as this dictionary's own: new ids in
// the active profile, a known spelling merged and not doubled.
func TestMergeLibraryTermsDropsForeignIDs(t *testing.T) {
	ctx := context.Background()
	st, err := sqlitestore.Open(ctx, t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	repo := st.Dictionary()
	now := time.Now()
	if err := repo.Put(ctx, store.Term{ID: "mine", Term: "Voxt", Enabled: true, CreatedAt: now, UpdatedAt: now}); err != nil {
		t.Fatal(err)
	}
	in := []store.Term{
		{ID: "mine", Term: "SGLang", Enabled: true, ProfileID: "other-mac-profile"}, // the other Mac's id clashes with ours
		{ID: "x", Term: "voxt", Aliases: []string{"vox t"}, Enabled: true, ProfileID: "other-mac-profile"},
	}
	n, err := mergeLibraryTerms(ctx, repo, in)
	if err != nil || n != 2 {
		t.Fatalf("merged %d, %v; want 2", n, err)
	}
	got, err := repo.List(ctx, "")
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 {
		t.Fatalf("terms = %+v, want SGLang added beside Voxt", got)
	}
	for _, tm := range got {
		if tm.Term == "Voxt" && (tm.ID != "mine" || len(tm.Aliases) != 1) {
			t.Fatalf("Voxt = %+v, want ours with the alias", tm)
		}
		if tm.Term == "SGLang" && tm.ID == "mine" {
			t.Fatalf("SGLang took the other Mac's id")
		}
	}
}

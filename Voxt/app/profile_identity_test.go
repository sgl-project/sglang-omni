package main

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/hehehai/actnowkit/family"
	"github.com/sgl-project/sglang-omni/Voxt/internal/actnow"
	"github.com/sgl-project/sglang-omni/Voxt/internal/edition"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/secrets"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

const testLinkPrefix = edition.Scheme + "://"

// A link meant for the other installation must neither switch profiles
// nor open a page. Exercise both directions in the two build variants.
func TestOtherEditionLinksRejected(t *testing.T) {
	a, _, _ := newTestApp(t)
	ctx := context.Background()
	repo := a.lib.store.Dictionary()
	if err := repo.CreateProfile(ctx, store.DictionaryProfile{ID: "work", Name: "Work"}); err != nil {
		t.Fatal(err)
	}
	other := "voxtpreview://"
	if edition.Preview {
		other = "voxtnew://"
	}
	a.navigate("/history")
	for _, path := range []string{"dictionary/profile?name=Work", "models", "language-models", "models/network", "/settings/privacy"} {
		a.toasts = nil
		a.openURL(other + path)
		if a.shownPath() != "/history" || len(a.toasts) != 1 {
			t.Errorf("other edition's %s: path %q, messages %d", path, a.shownPath(), len(a.toasts))
		}
	}
	profiles, err := repo.Profiles(ctx)
	if err != nil || len(profiles) != 2 || !profiles[0].Active || profiles[1].Active {
		t.Fatalf("other edition changed the dictionary: %+v, %v", profiles, err)
	}
}

func TestProfileNamespacesMatch(t *testing.T) {
	if secrets.Service != edition.Profile || selfBundleID != edition.BundleID {
		t.Fatal("storage and registration IDs must move together")
	}
	app, variant, err := family.ParseBundleID(selfBundleID)
	if err != nil || app.ID != actnow.AppID || (variant == family.Test) != edition.Preview {
		t.Fatalf("wrong family identity: %+v %s %v", app, variant, err)
	}
	for _, link := range actnow.Links {
		if !strings.HasPrefix(link, edition.Scheme+"://") {
			t.Fatalf("wrong edition for %q", link)
		}
	}
	root, err := os.UserConfigDir()
	if err != nil {
		t.Fatal(err)
	}
	if got := filepath.Dir(historySocketPath()); got != filepath.Join(root, edition.Profile) {
		t.Fatalf("history endpoint in %q", got)
	}
	home := t.TempDir()
	hub := models.HubIn(family.Dir{Root: previewFamilyRoot(home)})
	live := models.HubIn(family.Dir{Root: filepath.Join(home, "ActNow")})
	if hub == live || filepath.Dir(filepath.Dir(hub)) != filepath.Join(home, "VoxtPreviewFamily") {
		t.Fatalf("shared preview model library: %q", hub)
	}
	if checksReleases("windows", false, "2.2.1-preview.714.1") {
		t.Fatal("a local preview must not be replaced by a public installer")
	}
}

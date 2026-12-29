package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/hehehai/actnowkit/family"
	"github.com/sgl-project/sglang-omni/Voxt/internal/actnow"
	"github.com/sgl-project/sglang-omni/Voxt/internal/edition"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/secrets"
)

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

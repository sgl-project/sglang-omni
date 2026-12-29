package edition

import "testing"

func TestProfileIdentity(t *testing.T) {
	type identity struct{ name, profile, bundle, scheme string }
	want := identity{"Voxt", "VoxtNew", "dev.hehehai.voxtnew", "voxtnew"}
	if Preview {
		want = identity{"Voxt Preview", "VoxtPreview", "dev.hehehai.voxtnew.localpreview", "voxtpreview"}
	}
	if got := (identity{Name, Profile, BundleID, Scheme}); got != want {
		t.Fatalf("inconsistent identity: %+v", got)
	}
}

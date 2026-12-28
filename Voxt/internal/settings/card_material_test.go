package settings

import "testing"

func TestCardMaterialDefaultsAndMigration(t *testing.T) {
	if got := Defaults().Appearance.CardMaterial; got != CardMaterialFrosted {
		t.Fatalf("default card material = %q, want frosted", got)
	}
	for _, raw := range []string{"", `{"version":1}`, `{"version":4,"appearance":{"cardMaterial":"invalid"}}`} {
		var data []byte
		if raw != "" {
			data = []byte(raw)
		}
		migrated, err := Migrate(data)
		if err != nil {
			t.Fatalf("Migrate(%s): %v", raw, err)
		}
		if got := migrated.Appearance.CardMaterial; got != CardMaterialFrosted {
			t.Errorf("Migrate(%s) card material = %q, want frosted", raw, got)
		}
	}
	migrated, err := Migrate([]byte(`{"version":4,"appearance":{"cardMaterial":"opaque"}}`))
	if err != nil {
		t.Fatal(err)
	}
	if got := migrated.Appearance.CardMaterial; got != CardMaterialOpaque {
		t.Fatalf("saved opaque material = %q", got)
	}
}

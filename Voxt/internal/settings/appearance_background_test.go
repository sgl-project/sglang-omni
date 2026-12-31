package settings

import "testing"

func TestAppearanceBackgroundMigration(t *testing.T) {
	migrated, err := Migrate([]byte(`{"version":4,"appearance":{"background":" #EAF5F1 "}}`))
	if err != nil {
		t.Fatal(err)
	}
	if got := migrated.Appearance.Background; got != "#eaf5f1" {
		t.Fatalf("normalized background = %q", got)
	}
	migrated, err = Migrate([]byte(`{"version":4,"appearance":{"background":"not-a-colour"}}`))
	if err != nil {
		t.Fatal(err)
	}
	if got := migrated.Appearance.Background; got != "" {
		t.Fatalf("invalid background = %q, want the built-in theme", got)
	}
	legacy, err := Migrate([]byte(`{"version":1,"appearance":{"theme":"system"}}`))
	if err != nil {
		t.Fatal(err)
	}
	if legacy.Appearance.Background != "" {
		t.Fatalf("legacy background = %q", legacy.Appearance.Background)
	}
}

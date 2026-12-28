package transfer

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestAppearancePaletteTransfers(t *testing.T) {
	data := Data{Version: 13, Docs: map[string]string{
		settings.Key: `{"version":4,"appearance":{"theme":"system","palette":"#b25280"}}`,
	}}
	doc, err := Export(data, Source{Sections: []string{Appearance}})
	if err != nil {
		t.Fatal(err)
	}
	found := false
	for _, item := range doc.Items {
		if item.ID == "appearance.palette" {
			found = true
			if string(item.Value) != `"#b25280"` {
				t.Fatalf("exported palette = %s", item.Value)
			}
		}
	}
	if !found {
		t.Fatal("the custom accent was not exported")
	}

	legacy := Data{Version: 13, Docs: map[string]string{
		settings.Key: `{"version":4,"appearance":{"theme":"system"}}`,
	}}
	plan, err := Preview(legacy, doc, Options{Sections: []string{Appearance}})
	if err != nil {
		t.Fatal(err)
	}
	imported, err := settings.Migrate([]byte(plan.After.Docs[settings.Key]))
	if err != nil {
		t.Fatal(err)
	}
	if imported.Appearance.Palette != "#b25280" {
		t.Fatalf("imported palette = %q", imported.Appearance.Palette)
	}

	old, err := settings.Migrate([]byte(`{"version":1,"appearance":{"theme":"system"}}`))
	if err != nil {
		t.Fatal(err)
	}
	if old.Appearance.Palette != settings.DefaultPalette {
		t.Fatalf("legacy settings palette = %q", old.Appearance.Palette)
	}
}

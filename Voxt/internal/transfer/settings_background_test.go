package transfer

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestAppearanceBackgroundTransfers(t *testing.T) {
	data := Data{Version: 13, Docs: map[string]string{
		settings.Key: `{"version":4,"appearance":{"background":"#101817","palette":"#2bcfac"}}`,
	}}
	doc, err := Export(data, Source{Sections: []string{Appearance}})
	if err != nil {
		t.Fatal(err)
	}
	found := false
	for _, item := range doc.Items {
		if item.ID == "appearance.background" {
			found = true
			if string(item.Value) != `"#101817"` {
				t.Fatalf("exported background = %s", item.Value)
			}
		}
	}
	if !found {
		t.Fatal("the custom background was not exported")
	}
	plan, err := Preview(data, doc, Options{Sections: []string{Appearance}})
	if err != nil {
		t.Fatal(err)
	}
	imported, err := settings.Migrate([]byte(plan.After.Docs[settings.Key]))
	if err != nil {
		t.Fatal(err)
	}
	if imported.Appearance.Background != "#101817" || imported.Appearance.Palette != "#2bcfac" {
		t.Fatalf("imported palette = %+v", imported.Appearance)
	}
}

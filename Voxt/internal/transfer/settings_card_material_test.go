package transfer

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestCardMaterialTransfers(t *testing.T) {
	data := Data{Version: 13, Docs: map[string]string{
		settings.Key: `{"version":4,"appearance":{"cardMaterial":"opaque"}}`,
	}}
	doc, err := Export(data, Source{Sections: []string{Appearance}})
	if err != nil {
		t.Fatal(err)
	}
	found := false
	for _, item := range doc.Items {
		if item.ID == "appearance.cardMaterial" {
			found = true
			if string(item.Value) != `"opaque"` {
				t.Fatalf("exported card material = %s", item.Value)
			}
		}
	}
	if !found {
		t.Fatal("the card material was not exported")
	}

	legacy := Data{Version: 13, Docs: map[string]string{settings.Key: `{"version":4}`}}
	plan, err := Preview(legacy, doc, Options{Sections: []string{Appearance}})
	if err != nil {
		t.Fatal(err)
	}
	imported, err := settings.Migrate([]byte(plan.After.Docs[settings.Key]))
	if err != nil {
		t.Fatal(err)
	}
	if imported.Appearance.CardMaterial != settings.CardMaterialOpaque {
		t.Fatalf("imported card material = %q", imported.Appearance.CardMaterial)
	}
}

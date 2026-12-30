package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestCardMaterialSetting(t *testing.T) {
	a, _, tt := newTestApp(t)
	if got := a.settings.Get().Appearance.CardMaterial; got != settings.CardMaterialFrosted {
		t.Fatalf("fresh-install card material = %q, want frosted", got)
	}
	a.navigate("/settings/appearance")
	frames(tt)
	if !hasExact(tt, "Card material") {
		t.Fatalf("the appearance settings do not offer a card material: %q", tt.Texts())
	}
	click(t, tt, "Opaque")
	if got := a.settings.Get().Appearance.CardMaterial; got != settings.CardMaterialOpaque {
		t.Fatalf("choosing Opaque saved %q", got)
	}
	click(t, tt, "Frosted")
	if got := a.settings.Get().Appearance.CardMaterial; got != settings.CardMaterialFrosted {
		t.Fatalf("choosing Frosted saved %q", got)
	}

	for _, query := range []string{"material", "opaque", "frosted"} {
		a.settingsForm.search = query
		frames(tt)
		if !hasExact(tt, "Card material") {
			t.Errorf("settings search %q does not find Card material: %q", query, tt.Texts())
		}
	}
	i18n.SetLocale("zh-Hans")
	a.settingsForm.search = "毛玻璃"
	frames(tt)
	if !has(tt, "卡片材质") {
		t.Errorf("Chinese settings search does not find the material option: %q", tt.Texts())
	}
}

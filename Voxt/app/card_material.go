package main

import (
	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// sessionCardVibrancy is the system material behind every session card. The
// empty value is the pre-setting behaviour: frosted.
func sessionCardVibrancy(material string) mygo.Vibrancy {
	if material == settings.CardMaterialOpaque {
		return mygo.VibrancyNone
	}
	return mygo.VibrancyHUD
}

// sessionCardAlpha keeps the saved opacity for frosted cards; opaque cards do
// not depend on it. Reduce Transparency is applied by faceStyle.
func sessionCardAlpha(material string, opacity float64) float32 {
	if material == settings.CardMaterialOpaque {
		return 1
	}
	return layout.FaceAlpha(opacity)
}

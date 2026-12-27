package main

import (
	"math"

	"github.com/egoist/mygo/ui"
)

// defaultPalette is settings.DefaultPalette: views do not import settings.
const defaultPalette = "#0d9384"

var defaultLightTokens = makeTokens(false, brand{
	accent: ui.Hex("#0D9384"), hover: ui.Hex("#0B8174"), pressed: ui.Hex("#0A7064"), on: ui.Hex("#FFFFFF"),
	ink: ui.Hex("#007E68"), live: ui.Hex("#0D9384"), soft: ui.RGBA(13, 147, 132, .12),
})

var defaultDarkBrand = brand{
	accent: ui.Hex("#2BB3A3"), hover: ui.Hex("#4BBEB1"), pressed: ui.Hex("#25988B"), on: ui.Hex("#06201C"),
	ink: ui.Hex("#2BB3A3"), live: ui.Hex("#2BB3A3"), soft: ui.RGBA(43, 179, 163, .12),
}

var defaultDarkTokens = makeTokens(true, defaultDarkBrand)
var blackDarkTokens = makeTokensMode(true, defaultDarkBrand, true)

func paletteTokens(hex string, dark bool) *tokens {
	return paletteTokensMode(hex, dark, false)
}

// paletteTokensMode also draws the optional neutral pure-black dark theme.
// Its accent still follows the existing colour picker; only the neutral
// surfaces and ink change.
func paletteTokensMode(hex string, dark, black bool) *tokens {
	black = black && dark
	if hex == "" || hex == defaultPalette {
		if black {
			return blackDarkTokens
		}
		if dark {
			return defaultDarkTokens
		}
		return defaultLightTokens
	}
	return makeTokensMode(dark, customBrand(customAccent(hex, dark), dark), black)
}

// customAccent is the user's colour toned to serve as the green does: dark
// enough for white text in the light appearance, bright in the dark one.
func customAccent(hex string, dark bool) ui.Color {
	lightness, chroma, hue := ui.Hex(hex).Oklch()
	accentLightness := 0.48 + (lightness-0.55)*0.10
	if dark {
		accentLightness = max(0.73, 0.76+(lightness-0.55)*0.12)
	}
	return ui.Oklch(accentLightness, min(0.14, chroma*0.85), hue).SRGB()
}

// customBrand derives the rest of the family from accent, as far apart as
// the default's.
func customBrand(accent ui.Color, dark bool) brand {
	black, white := ui.Hex("#000000"), ui.Hex("#FFFFFF")
	if dark {
		bright := accent.Mix(white, .3)
		return brand{accent, accent.Mix(white, .08), accent.Mix(black, .11), accent.Mix(black, .86), bright, bright, accent.Alpha(.18)}
	}
	return brand{accent, accent.Mix(black, .1), accent.Mix(black, .19), white, accent, accent.Mix(white, .25), accent.Alpha(.13)}
}

var linearSRGB = func() [256]float64 {
	var linear [256]float64
	for i := range linear {
		x := float64(i) / 255
		if x <= 0.04045 {
			linear[i] = x / 12.92
		} else {
			linear[i] = math.Pow((x+0.055)/1.055, 2.4)
		}
	}
	return linear
}()

func contrastRatio(a, b ui.Color) float64 {
	luminance := func(c ui.Color) float64 {
		return 0.2126*linearSRGB[c.R] + 0.7152*linearSRGB[c.G] + 0.0722*linearSRGB[c.B]
	}
	x, y := luminance(a), luminance(b)
	return (max(x, y) + 0.05) / (min(x, y) + 0.05)
}

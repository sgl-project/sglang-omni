package main

import (
	"math"

	"github.com/egoist/mygo/ui"
)

// defaultPalette is settings.DefaultPalette: views do not import settings.
// The saved identifier stays compatible with earlier profiles; the colour
// it stands for is the prototype's green.
const defaultPalette = "#0d9384"

var defaultLightBrand = brand{
	accent: ui.Hex("#007E68"), hover: ui.Hex("#00715D"), pressed: ui.Hex("#006653"), on: ui.Hex("#FFFFFF"),
	ink: ui.Hex("#007E68"), live: ui.Hex("#12B896"), soft: ui.RGBA(0, 126, 104, .13),
}

var defaultLightTokens = makeTokens(false, defaultLightBrand)

var defaultDarkBrand = brand{
	accent: ui.Hex("#2BCFAC"), hover: ui.Hex("#3ADCB9"), pressed: ui.Hex("#24B898"), on: ui.Hex("#03201A"),
	ink: ui.Hex("#5DF0CE"), live: ui.Hex("#5DF0CE"), soft: ui.RGBA(43, 207, 172, .18),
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
	return paletteTokensFor(hex, "", dark, black)
}

// paletteTokensFor is the one palette source for the main window and every
// session card. An empty background keeps the selected built-in theme.
func paletteTokensFor(accent, background string, dark, black bool) *tokens {
	black = black && dark
	if background == "" {
		if accent == "" || accent == defaultPalette {
			if black {
				return blackDarkTokens
			}
			if dark {
				return defaultDarkTokens
			}
			return defaultLightTokens
		}
		return makeTokensMode(dark, customBrand(customAccent(accent, dark), dark), black)
	}

	brand := defaultLightBrand
	if dark {
		brand = defaultDarkBrand
	}
	if accent != "" && accent != defaultPalette {
		brand = customBrand(customAccent(accent, dark), dark)
	}
	if background == "#000000" && dark {
		return makeTokensMode(dark, brand, true)
	}
	backgroundColor := ui.Hex(background)
	return makeTokensBackground(dark, brand, black, &backgroundColor)
}

// Preserve the chosen fill unless it would disappear into the window.
func customAccent(hex string, dark bool) ui.Color {
	accent := ui.Hex(hex)
	surface, target := defaultLightTokens.Bg, ui.Hex("#000000")
	if dark {
		surface, target = defaultDarkTokens.Raised, ui.Hex("#FFFFFF")
	}
	for contrastRatio(accent, surface) < 1.5 {
		accent = accent.Mix(target, .10)
	}
	return accent
}

// Links need more contrast than a fill. Keep button labels readable
// through hover and press by moving the fill away from the label colour.
func customBrand(accent ui.Color, dark bool) brand {
	on := textOnFill(accent)
	target, surface := ui.Hex("#000000"), defaultLightTokens.Sidebar
	if dark {
		target, surface = ui.Hex("#FFFFFF"), defaultDarkTokens.Raised
	}
	ink := accent
	for contrastRatio(ink, surface) < 4.5 {
		ink = ink.Mix(target, .08)
	}
	away := ui.Hex("#000000")
	if on == away {
		away = ui.Hex("#FFFFFF")
	}
	soft := float32(.13)
	if dark {
		soft = .18
	}
	return brand{accent, accent.Mix(away, .09), accent.Mix(away, .18), on, ink, accent, accent.Alpha(soft)}
}

// textOnFill picks the more legible ink for an opaque status colour.
func textOnFill(fill ui.Color) ui.Color {
	black, white := ui.Hex("#000000"), ui.Hex("#FFFFFF")
	if contrastRatio(black, fill) > contrastRatio(white, fill) {
		return black
	}
	return white
}

func contrastRatio(a, b ui.Color) float64 {
	luminance := func(c ui.Color) float64 {
		return 0.2126*linearSRGB[c.R] + 0.7152*linearSRGB[c.G] + 0.0722*linearSRGB[c.B]
	}
	x, y := luminance(a), luminance(b)
	return (max(x, y) + 0.05) / (min(x, y) + 0.05)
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

func readableInk(background ui.Color, dark bool) ui.Color {
	design := ui.RGB(14, 28, 25)
	if dark {
		design = ui.RGB(227, 240, 237)
	}
	candidates := []ui.Color{design, ui.RGB(0, 0, 0), ui.RGB(255, 255, 255)}
	for _, candidate := range candidates {
		if contrastRatio(candidate, background) >= 4.5 {
			return candidate
		}
	}
	best := candidates[0]
	for _, candidate := range candidates {
		if contrastRatio(candidate, background) > contrastRatio(best, background) {
			best = candidate
		}
	}
	return best
}

// readableOpacity raises only a foreground that needs more contrast. Built-in
// themes do not pass through this adjustment.
func readableOpacity(background, ink ui.Color, wanted float32, ratio float64) float32 {
	onBackground := func(alpha float32) float64 {
		return contrastRatio(ink.Alpha(alpha).Over(background), background)
	}
	if onBackground(wanted) >= ratio {
		return wanted
	}
	if onBackground(1) < ratio {
		return 1
	}
	lo, hi := wanted, float32(1)
	for range 20 {
		mid := (lo + hi) / 2
		if onBackground(mid) >= ratio {
			hi = mid
		} else {
			lo = mid
		}
	}
	return hi
}

func readableColorOn(color, background ui.Color, ratio float64) ui.Color {
	if contrastRatio(color, background) >= ratio {
		return color
	}
	black, white := ui.Hex("#000000"), ui.Hex("#FFFFFF")
	target := white
	if contrastRatio(black, background) > contrastRatio(white, background) {
		target = black
	}
	for i := 1; i <= 20; i++ {
		next := color.Mix(target, float32(i)/20)
		if contrastRatio(next, background) >= ratio {
			return next
		}
	}
	return target
}

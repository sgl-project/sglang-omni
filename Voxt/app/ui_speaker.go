package main

import (
	"hash/fnv"
	"math"
	"strconv"
	"strings"

	"github.com/egoist/mygo/ui"
)

// Speaker colors encode identity, independently of a translated or corrected
// display name. Transcript text stays neutral; labels remain readable without
// color; larger meetings extend the categorical palette with extra hues.
func speakerColor(id string, dark bool) ui.Color {
	// Index 0 is the local microphone, in the brand's green, then the instructions' purple
	// and the prototype's blue; the other voices the model tells apart follow,
	// and more for any further label. None is orange: that is for problems.
	light := []string{"", "#5A3FC4", "#2F6FD0", "#9e5598", "#84253e", "#0f6d8c", "#6e600b", "#374a7e", "#a64355", "#234e02", "#7f0189", "#057300"}
	night := []string{"", "#C7B9FF", "#7FB2FF", "#e58fe0", "#ffb3bd", "#4fc8d8", "#eee6aa", "#a9e6f7", "#a7a87a", "#d1f245", "#6fb604", "#fcc2f1"}
	index := 0
	if id != "me" {
		if id == "" {
			return paletteTokens("", dark).Text70
		}
		if n, err := strconv.Atoi(strings.TrimLeft(id, "sp~")); err == nil && n > 0 {
			if n >= len(light) {
				return speakerHueColor(float64(n)*137.507764, dark)
			}
			index = n
		} else {
			h := fnv.New32a()
			_, _ = h.Write([]byte(id))
			index = 1 + int(h.Sum32()%uint32(len(light)-1))
		}
	}
	switch {
	case index == 0:
		return paletteTokens("", dark).AccentInk
	case dark:
		return ui.Hex(night[index])
	}
	return ui.Hex(light[index])
}

// Extend the categorical palette without cycling back onto an existing slot.
func speakerHueColor(degrees float64, dark bool) ui.Color {
	hue := math.Mod(degrees, 360)
	if hue > 10 && hue < 60 { // orange is for problems
		hue += 180
	}
	h := hue / 60
	x := 1 - math.Abs(math.Mod(h, 2)-1)
	var r, g, b float64
	switch int(h) {
	case 0:
		r, g = 1, x
	case 1:
		r, g = x, 1
	case 2:
		g, b = 1, x
	case 3:
		g, b = x, 1
	case 4:
		r, b = x, 1
	default:
		r, b = 1, x
	}
	base, span := 0.10, 0.55
	target, surface := ui.Hex("#000000"), defaultLightTokens.Bg
	if dark {
		base, span = 0.45, 0.50
		target, surface = ui.Hex("#ffffff"), defaultDarkTokens.Bg
	}
	color := ui.RGB(uint8((base+span*r)*255), uint8((base+span*g)*255), uint8((base+span*b)*255))
	for range 16 {
		if contrastRatio(color, surface) >= 4.5 {
			break
		}
		color = color.Mix(target, 0.1)
	}
	return color
}

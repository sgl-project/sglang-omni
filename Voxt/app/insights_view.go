package main

// Home's Insights, above Activity: what Voxt has written for the user,
// the time it saved, their speed and the time they spoke, with Share,
// which opens the cards of them (insights_deck.go).

import (
	"github.com/egoist/mygo/ui"
)

const (
	insightsPartsGap = 4  // between a number, its unit and the next number
	insightsUnitGap  = 10 // more after a unit that another number follows
)

// insightsParts is a number and its unit, then the next: "2 hours 34
// minutes", the numbers large. They are never cut (NoWrap): what holds
// them is at least as wide as they are.
func insightsParts(c *ui.Context, parts []insightsPart, size, unitSize float32, ink, unitInk ui.Color) {
	ui.Row(c.Key("parts")).Gap(insightsPartsGap).AlignItems(ui.End).Children(func() {
		for i, part := range parts {
			ui.Text(c, part.Value).FontSize(size).FontWeight(600).TextColor(ink).FontFeatures("tnum").SingleLine().NoWrap()
			margin := float32(insightsUnitGap)
			if i == len(parts)-1 {
				margin = 0
			}
			ui.Text(c, part.Unit).FontSize(unitSize).FontWeight(500).TextColor(unitInk).SingleLine().NoWrap().Margin(0, margin, size*0.14, 0)
		}
	})
}

// insightsPartsWidth is the width insightsParts takes for parts.
func insightsPartsWidth(c *ui.Context, parts []insightsPart, size, unitSize float32) float32 {
	if len(parts) == 0 {
		return 0
	}
	width := float32(insightsPartsGap*(2*len(parts)-1) + insightsUnitGap*(len(parts)-1))
	for _, part := range parts {
		value, _ := c.MeasureText(0, ui.Span{Text: part.Value, Size: size, Weight: 600, Features: "tnum"})
		unit, _ := c.MeasureText(0, ui.Span{Text: part.Unit, Size: unitSize, Weight: 500})
		width += value + unit
	}
	return width
}

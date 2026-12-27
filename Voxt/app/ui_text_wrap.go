package main

import (
	"math"
	"strings"
	"unicode/utf16"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// wrappedLines is text as it wraps at width.
func wrappedLines(text string, size float32, weight int, font string, width float32) []string {
	shaped := ui.ShapeText(text, ui.Font{Family: font, Size: size, Weight: weight}, width)
	top := func(index int) float32 { return shaped.CaretAt(ui.TextCaretPosition{Index: index}).Y }
	var lines []string
	start, y, index := 0, top(0), 0
	for i, r := range text {
		if at := top(index); at > y+size/2 {
			lines = append(lines, strings.TrimRight(text[start:i], " \n"))
			start, y = i, at
		}
		index += utf16.RuneLen(r)
	}
	return append(lines, strings.TrimRight(text[start:], " \n"))
}

// paragraphs is text's paragraphs, where each starts in it.
func paragraphs(text string) (parts []string, at []int) {
	start := 0
	for _, part := range strings.Split(text, "\n") {
		if strings.TrimSpace(part) != "" {
			parts, at = append(parts, part), append(at, start)
		}
		start += len(part) + 1
	}
	return parts, at
}

// guessLong estimates how high a long result's text is.
func guessLong(key ovSized) float32 {
	parts, _ := paragraphs(key.text)
	height := float32(0)
	for index, part := range parts {
		if index > 0 {
			height += layout.CardParaGap
		}
		height += layout.CardLongLine * max(1, float32(math.Ceil(float64(textWidth(part, float64(key.size)))/float64(key.wrap))))
	}
	return max(height, layout.CardLongLine)
}

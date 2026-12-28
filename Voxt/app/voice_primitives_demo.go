package main

// The fixture demo's page of the voice surfaces' building blocks
// (voice_primitives.go): each in the light and the dark appearance and
// with less motion, looping, to look at one by one.

import (
	"math"
	"strings"
	"time"

	"github.com/egoist/mygo/ui"
)

// voicePrimitivesDemoState is the page's fixture: its title, and the
// level and progress the still column shows.
type voicePrimitivesDemoState struct {
	Title    string  `json:"title"`
	Level    float64 `json:"level"`
	Progress float64 `json:"progress"`
}

// voicePrimitivesDemoUI is what the page keeps between frames.
type voicePrimitivesDemoUI struct {
	epoch time.Time
	words [3]wordsComing
}

// voiceDemoSentence is what the words column streams, word by word.
const voiceDemoSentence = "The release moves to Thursday, so the review can start on Monday as planned."

func voicePrimitivesDemo(c *ui.Context, state voicePrimitivesDemoState, local *voicePrimitivesDemoUI) {
	now := c.Now()
	if local.epoch.IsZero() {
		local.epoch = now
	}
	t := now.Sub(local.epoch)
	c.After(frameTime) // the page loops
	saved := c.Theme()
	light, dark := *ui.LightTheme(), *ui.DarkTheme()
	ui.Scroll(c.Key("voice-primitives")).Fill().Children(func() {
		ui.Column(c).Padding(24).Gap(16).Children(func() {
			ui.Text(c, state.Title).FontSize(fsSection).FontWeight(600)
			ui.Row(c).Gap(16).AlignItems(ui.Start).Children(func() {
				for i, col := range []struct {
					name   string
					theme  *ui.Theme
					motion bool
				}{{"Light", &light, true}, {"Dark", &dark, true}, {"Reduced motion", &light, false}} {
					c.SetTheme(col.theme)
					voicePrimitivesColumn(c.Key(i), col.name, state, local, i, t, col.motion)
					c.SetTheme(saved)
				}
			})
		})
	})
}

// voicePrimitivesColumn is one appearance's column: the four blocks on a
// desk of its own, t into the loop.
func voicePrimitivesColumn(c *ui.Context, name string, state voicePrimitivesDemoState, local *voicePrimitivesDemoUI, i int, t time.Duration, motion bool) {
	k := tok(c.Theme())
	desk := ui.Hex("#E6ECEA")
	if c.Theme().Dark {
		desk = ui.Hex("#0C1514")
	}
	secs := t.Seconds()
	level, progress := state.Level, state.Progress
	if motion {
		level = 0.5 + 0.4*math.Sin(2*math.Pi*secs/vBeat.Seconds())
		progress = math.Mod(secs/4, 1)
	}
	at := func(period time.Duration) time.Time { // the start of the loop's current round
		return c.Now().Add(-time.Duration(math.Mod(secs, period.Seconds()) * float64(time.Second)))
	}
	const w = 280
	ui.Column(c).Width(w + 32).Padding(16).Gap(14).Radius(vRadiusGroup).Background(desk).Children(func() {
		ui.Text(c, name).FontSize(fsCaption).FontWeight(600).TextColor(k.Text)
		voiceDemoPanel(c, k, func() {
			voiceDemoLabel(c, k, "Thin line")
			for _, l := range []struct {
				name string
				line thinLine
			}{
				{"Listening", thinLine{Mode: lineListen, Level: level, Motion: motion}},
				{"Quiet", thinLine{Mode: lineListen, Epoch: at(vBeat), Motion: motion}},
				{"Thinking", thinLine{Mode: lineThink, Epoch: at(vSweep), Motion: motion}},
				{"Filling", thinLine{Mode: lineFill, Progress: progress, Motion: motion}},
				{"Done", thinLine{Mode: lineDone, Epoch: at(2 * vBeat), Motion: motion}},
			} {
				ui.Column(c).Gap(6).Children(func() {
					ui.Text(c, l.name).FontSize(fsMicro).TextColor(k.Text2)
					drawThinLine(c, l.name, w-32, l.line)
				})
			}
		})
		voiceDemoPanel(c, k, func() {
			voiceDemoLabel(c, k, "Glowing words")
			glowWords(c, "glow", "Reading the selection", 13, 500, at(vSweep), motion)
		})
		voiceDemoPanel(c, k, func() {
			voiceDemoLabel(c, k, "Soft paper")
			ui.Box(c).Height(64).Shrink(0).Children(func() {
				since := time.Duration(math.Mod(secs, 3) * float64(time.Second))
				paper := ui.Column(c.Key("paper")).Fill().Padding(12).Radius(vRadiusGroup).Background(k.Raised).Border(0.5, k.PopLine)
				softPaper(c, paper, since, motion).Children(func() {
					ui.Text(c, "A card settles in").FontSize(13).TextColor(k.Text)
				})
			})
		})
		voiceDemoPanel(c, k, func() {
			voiceDemoLabel(c, k, "Words coming in")
			words := strings.Fields(voiceDemoSentence)
			n := min(int(math.Mod(secs, 6)/0.25), len(words))
			if !motion {
				n = len(words)
			}
			text := strings.Join(words[:n], " ")
			wordsIn(c, &local.words[i], text, 13, k.Text, motion).Width(w - 32)
		})
	})
}

// voiceDemoPanel is a floating surface (float, line.strong, elev.floating).
func voiceDemoPanel(c *ui.Context, k *tokens, body func()) {
	ui.Column(c).Padding(16).Gap(10).Radius(vRadiusCard).Background(k.Pop).Border(0.5, k.PopLine).
		Shadow(0, 18, 48, 0, k.Shade(.5)).Children(body)
}

func voiceDemoLabel(c *ui.Context, k *tokens, text string) {
	ui.Text(c, text).FontSize(fsMicro).FontWeight(600).TextColor(k.Text3)
}

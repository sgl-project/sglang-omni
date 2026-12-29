package main

// Design tokens: the prototype's (docs/colours.md). One ink for every
// text, fill and line, told apart by its opacity only; one green for what
// is on, chosen or the main action; the instructions' purple; and the state colours.
// The main window, the overlays and the cards all read them. applyTheme
// puts them into MyGo's Theme, so that MyGo's widgets follow them; views
// read the rest with tok(t).

import (
	"fmt"

	"github.com/egoist/mygo/ui"
)

// Radii, DIPs at 100 % (scale them with px).
const (
	radiusControl = 6  // buttons, inputs, list rows
	radiusCard    = 10 // cards, dialogs, popovers
)

// Type scale, DIPs at 100 % (px(t, fsBody)).
const (
	fsTitle   = 20   // large numbers, not in Settings
	fsSection = 15   // page titles (the top bar) and dialog titles, not in a page's content
	fsBody    = 13   // text
	fsCaption = 12   // a row's description, secondary lines
	fsMono    = 11.5 // instructions, in the monospaced font
	fsMicro   = 11   // group names, chips, keyboard hints
)

// hairline is the width of outlines and of the lines between rows.
const hairline = 0.5

// Spacing steps, DIPs at 100 %: 4, 8, 12, 16, 20, 24, 32.
const (
	sp1 = 4
	sp2 = 8
	sp3 = 12
	sp4 = 16
	sp5 = 20
	sp6 = 24
	sp8 = 32
)

// brand is the green and what follows it: all that a custom colour changes.
type brand struct {
	accent, hover, pressed ui.Color // switches, the primary button, progress
	on                     ui.Color // text on accent
	ink                    ui.Color // the green as text: links, word buttons
	live                   ui.Color // status dots, the most active day, the moving light
	soft                   ui.Color // what is selected in a list, a menu's highlighted row
}

// tokens are the colours of one appearance.
type tokens struct {
	ink, shade ui.Color // read with Ink and Shade
	shadeK     float32

	Bg         ui.Color // pages, dialogs
	Sidebar    ui.Color // both sidebars, over the window's background
	Pop        ui.Color // the overlays and the cards
	PopWindow  ui.Color // Pop in the window, opaque: nothing blurs what is behind it there
	PopLine    ui.Color // their outline
	Raised     ui.Color // a card lying on another surface
	Subtle     ui.Color // a group's card (cardFace)
	SubtleLine ui.Color // its outline

	RowHover  ui.Color // a list's row under the pointer
	NodeHover ui.Color // a layer of instructions under it
	Hover     ui.Color // navigation and ghost buttons under the pointer
	Fill      ui.Color // chips, key recorders, bubbles
	Pressed   ui.Color // what is chosen in a sidebar or among tabs; a ghost button pressed
	Line      ui.Color // between the rows of a card
	Field     ui.Color // text inputs

	// The four steps of text; a few places take another opacity with Ink.
	Text   ui.Color // body, titles, buttons' words
	Text70 ui.Color // icon buttons, tabs, chips, copy buttons
	Text2  ui.Color // descriptions, values at the right
	Text3  ui.Color // group names, footnotes, ordinals, placeholders

	Accent, AccentHover, AccentPressed, OnAccent, AccentInk, Live, AccentSoft ui.Color // brand

	Lab, LabHover, LabButton, LabButtonHover ui.Color
	Success, Warning, Danger, Yellow         ui.Color // Danger: recording too
}

// Ink is the ink at opacity a: every text, fill and line is one.
func (k *tokens) Ink(a float32) ui.Color { return k.ink.Alpha(a) }

// Shade is a shadow's colour at opacity a, lighter in the light appearance.
func (k *tokens) Shade(a float32) ui.Color { return k.shade.Alpha(a * k.shadeK) }

func makeTokens(dark bool, b brand) *tokens {
	return makeTokensMode(dark, b, false)
}

func makeTokensMode(dark bool, b brand, black bool) *tokens {
	return makeTokensBackground(dark, b, black, nil)
}

func makeTokensBackground(dark bool, b brand, black bool, background *ui.Color) *tokens {
	black = black && dark && (background == nil || *background == ui.Hex("#000000"))
	k := &tokens{
		ink: ui.RGB(17, 17, 17), shade: ui.RGB(0, 0, 0), shadeK: .45,
		Bg: ui.Hex("#FFFCF5"), Sidebar: ui.RGBA(247, 244, 237, .9), Pop: ui.RGBA(255, 255, 255, .97), PopWindow: ui.RGBA(255, 255, 255, 1),
		Raised: ui.Hex("#FFFFFF"), Subtle: ui.Hex("#FFFFFF"), NodeHover: ui.Hex("#FAF8F2"),
		Lab: ui.Hex("#6B4FD8"), LabHover: ui.Hex("#5A3FC4"), LabButton: ui.Hex("#6B4FD8"), LabButtonHover: ui.Hex("#5C40C9"),
		Success: ui.Hex("#1E9B47"), Warning: ui.Hex("#B86200"), Danger: ui.Hex("#D93025"), Yellow: ui.Hex("#8F7400"),
	}
	subtleLine := float32(.1)
	if dark {
		*k = tokens{
			ink: ui.RGB(242, 242, 242), shade: ui.RGB(0, 0, 0), shadeK: 1,
			Bg: ui.Hex("#151515"), Sidebar: ui.RGBA(28, 28, 28, .9), Pop: ui.RGBA(35, 35, 35, .97), PopWindow: ui.RGBA(35, 35, 35, 1),
			Raised: ui.Hex("#232323"),
			Lab:    ui.Hex("#B3A3FF"), LabHover: ui.Hex("#C7B9FF"), LabButton: ui.Hex("#7B5CF0"), LabButtonHover: ui.Hex("#8A6EF5"),
			Success: ui.Hex("#34C759"), Warning: ui.Hex("#FFB340"), Danger: ui.Hex("#FF6961"), Yellow: ui.Hex("#FFD60A"),
		}
		k.Subtle, k.NodeHover, subtleLine = k.Ink(.035), k.Ink(.07), .07
	}
	if black {
		// Neutral, not merely very dark: no green cast in the ink, cards or
		// sidebar. The existing brand colour remains the user's accent.
		k.ink = ui.RGB(255, 255, 255)
		k.Bg = ui.Hex("#000000")
		k.Sidebar = ui.Hex("#000000")
		k.Pop = ui.RGBA(18, 18, 18, .97)
		k.PopWindow = ui.Hex("#000000")
		k.Raised = ui.Hex("#181818")
		k.Subtle, k.NodeHover = k.Ink(.035), k.Ink(.07)
	}
	if background != nil {
		k.Bg = *background
		k.Pop = background.Alpha(.97)
		k.PopWindow = *background
		k.Sidebar = background.Alpha(.9)
		k.Raised = background.Mix(ui.RGB(255, 255, 255), .04)
		if contrastRatio(ui.RGB(14, 28, 25), *background) > contrastRatio(ui.RGB(255, 255, 255), *background) {
			k.Raised = background.Mix(ui.RGB(14, 28, 25), .04)
		}
		k.Subtle = k.Raised
		k.ink = readableInk(*background, dark)
	}
	k.PopLine, k.SubtleLine, k.Field = k.Ink(.14), k.Ink(subtleLine), k.Shade(.25)
	k.RowHover, k.Hover, k.Fill, k.Pressed, k.Line = k.Ink(.05), k.Ink(.06), k.Ink(.08), k.Ink(.12), k.Ink(.07)
	k.Text, k.Text70 = k.Ink(.88), k.Ink(.70)
	// Dark ink on white needs more coverage than light ink on black.
	k.Text2, k.Text3 = k.Ink(.66), k.Ink(.61)
	if dark {
		k.Text2, k.Text3 = k.Ink(.62), k.Ink(.55)
	}
	k.Accent, k.AccentHover, k.AccentPressed, k.OnAccent = b.accent, b.hover, b.pressed, b.on
	k.AccentInk, k.Live, k.AccentSoft = b.ink, b.live, b.soft
	if background != nil || black {
		k.Text = k.Ink(readableOpacity(k.Bg, k.ink, .88, 4.5))
		k.Text70 = k.Ink(readableOpacity(k.Bg, k.ink, .70, 4.5))
		k.Text2 = k.Ink(readableOpacity(k.Bg, k.ink, .50, 4.5))
		k.Text3 = k.Ink(readableOpacity(k.Bg, k.ink, .40, 4.5))
		k.PopLine = k.Ink(readableOpacity(k.Bg, k.ink, .14, 3))
		k.SubtleLine = k.Ink(readableOpacity(k.Bg, k.ink, .10, 3))
		k.Line = k.Ink(readableOpacity(k.Bg, k.ink, .07, 3))
		k.AccentInk = readableColorOn(k.Accent, k.Bg, 4.5)
	}
	return k
}

// cardFace gives e the face of a group's card, a layer of
// instructions: white in a fine ring and a shadow; in the dark the ink at
// fill inside a stroke at line.
func cardFace(t *ui.Theme, e ui.Element, fill, line float32) ui.Element {
	k := tok(t)
	if t.Dark {
		return e.Background(k.Ink(fill)).Border(hairline, k.Ink(line))
	}
	// The clear border keeps a card's size the same in both appearances.
	return e.Background(k.Subtle).Border(hairline, ui.Color{}).Shadow(0, 0, 0, hairline, k.SubtleLine).Shadow(0, 1, 2, 0, k.shade.Alpha(.05))
}

// The theme's Focus keeps the custom colour when a local theme overrides
// Accent (the instructions' buttons, the sidebar's icons).
const focusAlpha = .6

func tok(t *ui.Theme) *tokens {
	black := t.Dark && t.Background == ui.Hex("#000000")
	defaults := paletteTokensMode("", t.Dark, black)
	accent := ui.RGB(t.Focus.R, t.Focus.G, t.Focus.B)
	customAccent := accent != defaults.Accent && t.Focus == accent.Alpha(focusAlpha) && t.Selection == accent.Alpha(.22)
	if customAccent {
		defaults = makeTokensMode(t.Dark, customBrand(accent, t.Dark), black)
	}
	background := ""
	if t.Background != defaults.Bg {
		background = fmt.Sprintf("#%02x%02x%02x", t.Background.R, t.Background.G, t.Background.B)
	}
	if background != "" {
		brand := defaultLightBrand
		if t.Dark {
			brand = defaultDarkBrand
		}
		if customAccent {
			brand = customBrand(accent, t.Dark)
		}
		backgroundColor := ui.Hex(background)
		defaults = makeTokensBackground(t.Dark, brand, black, &backgroundColor)
	}
	// A session card can tint its panel independently of the window.
	if t.Panel != defaults.PopWindow && t.Panel.A == 255 && t.PanelBorder == defaults.PopLine {
		card := *defaults
		card.Pop, card.PopWindow = t.Panel.Alpha(.97), t.Panel
		for step := 1; step <= 10 && contrastRatio(card.AccentInk, t.Panel) < 4.5; step++ {
			card.AccentInk = defaults.AccentInk.Mix(card.ink, float32(step)/10)
		}
		return &card
	}
	return defaults
}

// styleTheme puts the tokens into th, MyGo's theme.
func styleTheme(th *ui.Theme, palette string) {
	styleThemeMode(th, palette, false)
}

func styleThemeMode(th *ui.Theme, palette string, black bool) {
	styleThemeColors(th, palette, "", black)
}

func styleThemeColors(th *ui.Theme, palette, background string, black bool) {
	styleThemeTokens(th, paletteTokensFor(palette, background, th.Dark, black))
}

func styleThemeTokens(th *ui.Theme, k *tokens) {
	th.Background = k.Bg
	th.Surface, th.SurfaceHover, th.SurfacePressed, th.Border = k.Ink(.10), k.Ink(.14), k.Ink(.20), k.Ink(.14)
	th.ButtonEdge, th.ButtonShadow = k.Ink(.12), k.Shade(.3)
	th.Field, th.FieldBorder = k.Field, k.Ink(.14)
	th.Panel, th.PanelBorder, th.PanelShadow, th.Highlight = k.PopWindow, k.PopLine, k.Shade(.5), k.AccentSoft
	th.Inverse, th.InverseText = k.PopWindow, k.Ink(1) // tooltips
	th.Text, th.TextMuted = k.Text, k.Text3
	th.Accent, th.AccentHover, th.AccentPressed, th.AccentText = k.Accent, k.AccentHover, k.AccentPressed, k.OnAccent
	th.Danger, th.Warning, th.Success = k.Danger, k.Warning, k.Success
	th.Selection = k.Accent.Alpha(.22)
	th.Focus = k.Accent.Alpha(focusAlpha)
	th.Scrollbar = k.Ink(.14)
	th.Radius = radiusControl
}

// readingWeight lowers medium (500) body text to regular (400) for the serif
// preset: Charter and Songti SC have no medium weight, and Core Text promotes
// 500 to bold, while Mono keeps its medium weight.
func readingWeight(font string, weight int) int {
	if font == "Charter, Songti SC" && weight == 500 {
		return 400
	}
	return weight
}

// readingFont applies font to el when non-empty.
func readingFont(el ui.Element, font string) ui.Element {
	if font != "" {
		el.Font(font)
	}
	return el
}

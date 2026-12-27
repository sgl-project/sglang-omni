package main

// The session overlay's view and its UI-local state. Native window lifetime,
// session projection, measurement ownership, and actions live in session files.

import (
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/egoist/mygo/ui/markdown"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// overlayMode is what the overlay shows.
type overlayMode string

const (
	ovHidden    overlayMode = ""
	ovRecording overlayMode = "recording"
	ovWorking   overlayMode = "working"
	ovNotice    overlayMode = "notice"
	ovAnswer    overlayMode = "answer"
)

func (mode overlayMode) String() string {
	if mode == ovHidden {
		return "hidden"
	}
	return string(mode)
}

// sessionOverlayLocalUI owns widget state that is not part of the session DTO.
type sessionOverlayLocalUI struct {
	lines         linesScroll
	cardScroll    ui.ScrollState
	cardScrollKey string
	sourceScroll  ui.ScrollState
	face          sheetFace // the card's, on its way to its size
	cardThumbs    []*ui.Bitmap
	cardPreviews  []answerInputPreview
	cardResizing  bool // a resize handle of the answer card or the recording bar is held
	langScroll    ui.ScrollState
	// mdCard and mdBubble are how the card's and its bubbles' Markdown
	// renders (overlay_card_markdown.go).
	mdCard, mdBubble markdown.Options
}

type sessionOverlayLocal struct {
	Overlay *sessionOverlayLocalUI
	Card    *answerCardUI
}

type sessionOverlayLayout struct {
	Width, Height int
	Radius, Alpha float32
	Palette       string
	ReadingFont   string
	DarkFace      bool // note (luojiaxuan): settings.Overlay.Dark
	BlackFace     bool // settings.Appearance.Theme == black
	ShowTime      bool
	LiveLines     bool
	AlignLeft     bool // settings.Overlay.Align
	Top           bool
	Reveal        bool
	Measured      map[ovSized]ovMeasured
	Exact         bool
	LiveID        string
	LiveWidth     int
	LiveHeight    int
	LiveFaceW     int
	StreamHeight  float32
	// CardScrolls is whether the answer card's body is as high as the
	// screen's room lets it be: below that the card grows to its text,
	// and the body does not scroll.
	CardScrolls bool
	// Moving: the face is on its way to Width; Height is where it is.
	Moving bool
}

// sessionOverlayAnimation is what moves in a frame: Phase seconds in, and
// the waveform's bars at a time as they glide (Wave; nil: straight from
// the levels), which its drawing asks for at every frame it paints.
type sessionOverlayAnimation struct {
	Motion bool
	Phase  float64
	Wave   func(time.Time) layout.Wave
}

type sessionOverlayMeasurement struct {
	Key           ovSized
	Width, Height float32
}

func sessionOverlayContent(
	state func() *sessionOverlayViewState,
	layoutState func() sessionOverlayLayout,
	actions sessionOverlayActions,
	local sessionOverlayLocal,
	animation func() sessionOverlayAnimation,
	onMeasured func([]sessionOverlayMeasurement),
	onReveal func(),
) func(*ui.Context) {
	return func(context *ui.Context) {
		sessionOverlayView(context, state(), layoutState(), actions, local, animation(), onMeasured, onReveal)
	}
}

func sessionOverlayView(
	context *ui.Context,
	state *sessionOverlayViewState,
	layoutState sessionOverlayLayout,
	actions sessionOverlayActions,
	local sessionOverlayLocal,
	animation sessionOverlayAnimation,
	onMeasured func([]sessionOverlayMeasurement),
	onReveal func(),
) {
	theme := overlayTheme(layoutState.Palette, layoutState.DarkFace)
	if state.Mode == ovAnswer {
		theme = sessionCardTheme(layoutState.Palette, layoutState.DarkFace)
		theme.Scrollbar = ui.Transparent // long answers fade at the foot (cardFade)
	}
	context.SetTheme(theme)
	defer context.Root().Background(ui.Transparent)
	sessionOverlayMeasure(context, state, layoutState, onMeasured)
	if layoutState.Reveal && onReveal != nil {
		onReveal()
	}
	if !animation.Motion {
		context.DisableAnimations()
	}
	switch {
	case animation.Motion && (state.Mode == ovRecording || state.Mode == ovWorking || state.Mode == ovAnswer && state.Card != nil && (state.Card.Recording || state.Card.Busy && !state.Card.Conversation)):
		context.After(layout.Tick)
	case state.Mode == ovWorking && !state.Pill.Slow:
		context.After(250 * time.Millisecond) // × shows after pillSlowAfter, with less motion too
	}
	look := pillLook{lines: layoutState.LiveLines, left: layoutState.AlignLeft, font: layoutState.ReadingFont, scroll: &local.Overlay.lines,
		motion: animation.Motion, phase: animation.Phase, wave: animation.Wave, w: layoutState.Width}
	look.linesW, look.linesH = linesRoom(&state.Pill, layoutState.Width, layoutState.Height)
	local.Overlay.face.liveLines = layoutState.LiveLines && (state.Mode == ovRecording || state.Mode == ovWorking)
	root := ui.Column(context).Fill().Padding(layout.Pad)
	if local.Overlay.face.up = !layoutState.Top; !layoutState.Top {
		root.Justify(ui.End)
	}
	root.Children(func() {
		switch state.Mode {
		case ovAnswer:
			face := overlaySurface(ui.Column(context.Key("ov-face")).Fill(), sessionCardColors(context.Theme()), layoutState.Radius, layoutState.Alpha)
			hover := face.Hovered()
			drawn := layoutState
			drawn.Height, drawn.Moving = paperFace(context, face, &local.Overlay.face, state.SessionID, layoutState.Width, layoutState.Height,
				state.Card != nil && state.Card.Long, local.Overlay.cardResizing, animation.Motion)
			face.Children(func() {
				overlayCard(context, state, drawn, actions, local, animation, hover, onMeasured)
			})
			actions.cardHovered(hover)
		case ovNotice:
			overlayNotice(context, state.Notice, layoutState.Radius, layoutState.Alpha, actions)
		default:
			local.Overlay.face.pillFor = state.SessionID // the card that comes next rises from here (sheetFace)
			face := voiceFace(context, ui.Column(context.Key("ov-face")), layoutState.Radius, layoutState.Alpha).DragWindow().ContextMenu(placeMenu(actions.resetVoicePlace))
			if layoutState.LiveLines { // it grows by a line as the cards do
				paperFace(context, face, &local.Overlay.face, "bar "+state.SessionID, layoutState.Width, layoutState.Height, false, local.Overlay.cardResizing, animation.Motion)
			}
			face.Children(func() {
				overlayPill(context, state, look, actions)
				if layoutState.LiveLines && (layoutState.Height > layout.PillH || local.Overlay.cardResizing) {
					cardResizeEdges(context, cardEdgesAll, actions.resizeCard, actions.endCardResize, &local.Overlay.cardResizing)
				}
			})
		}
	})
}

func sessionCardTheme(palette string, dark bool) *ui.Theme {
	// The original overlay had neutral faces and an accent only on controls.
	t := overlayThemeMode(palette, dark, dark)
	if palette == "" || palette == defaultPalette {
		accent := ui.Hex("#0A78F2")
		if dark {
			accent = ui.Hex("#2BB3A3")
		}
		k := *tok(t)
		k.Accent = accent
		styleThemeTokens(t, &k)
	}
	return t
}

func sessionCardColors(t *ui.Theme) *tokens {
	k := *tok(t)
	k.Pop = ui.RGB(250, 250, 252)
	k.PopLine = ui.RGBA(0, 0, 0, .10)
	if t.Dark {
		k.Pop = ui.RGB(22, 22, 26)
		k.PopLine = ui.RGBA(255, 255, 255, .12)
	}
	return &k
}

func overlayTheme(palette string, dark bool) *ui.Theme {
	return overlayThemeMode(palette, dark, false)
}

func overlayThemeMode(palette string, dark, black bool) *ui.Theme {
	theme := *ui.LightTheme()
	if dark || black {
		theme = *ui.DarkTheme()
	}
	styleThemeMode(&theme, palette, black)
	return &theme
}

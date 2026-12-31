package main

// The input box's view (rewrite_box.go): the Rewrite card's dark face
// with the selected text, an editable text box, the pictures'
// thumbnails (each with a remove button), the voice line for the spoken
// instruction, and a line for an error.

import (
	"math"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

type boxBitmap = ui.Bitmap

// rewriteBoxLocalUI owns widget state that is not part of the box's content.
type rewriteBoxLocalUI struct {
	text         string
	segmentText  map[int]*string
	paste        *boxPasteUI
	pasteFocusID int
	pasteCaret   int
	expandedText map[string]bool
	previewImage int
	addOpen      bool
	moreOpen     bool // the header's ⋯
	// fit is what the last paint measured of the face (boxFitMeasure).
	fit           boxFitMeasure
	face          sheetFace
	resizing      bool // a resize handle is held
	editorID      int
	editorStart   int
	editorEnd     int
	editorActive  bool
	typing        bool // a text field has the keyboard in this frame
	inputScroll   ui.ScrollState
	turnScroll    ui.ScrollState
	turnsKey      string
	turnStreaming bool
	textScroll    ui.ScrollState
	previewScroll ui.ScrollState
	heardScroll   ui.ScrollState // the voice preview's
}

type boxPasteUI struct {
	index    int
	original string
	prefix   string
	suffix   string
	suffixID int
	start    int
	end      int
}

var decodeBoxBitmap = ui.DecodeBitmap

// boxThumb is a thumbnail's size in the box.
const boxThumb = 72

type boxDropWindow interface {
	boxWindow
	OnFileDrop(func(*mygo.FileDropEvent)) func()
	OnMove(func()) func()
}

var newBoxNativeWindow = func(options mygo.WindowOptions) boxDropWindow { return mygo.NewWindow(options) }

// newBoxWindow creates the input box's window: an ordinary one, above
// every window until it takes the front (cardFront), or a panel with
// options.Panel (boxPanel).
func newBoxWindow(view func() (rewriteBoxViewState, *rewriteBoxLocalUI), actions rewriteBoxActions, options mygo.WindowOptions) boxWindow {
	options.Content = hudContent(func(context *ui.Context) {
		state, local := view()
		scaledCardView(state.scale, func(context *ui.Context) {
			rewriteBoxView(context, state, actions, local)
			if actions.drawn != nil {
				actions.drawn()
			}
		})(context)
	})
	options.Vibrancy = mygo.VibrancyHUD
	options.NonActivating = false // it takes typing; an ordinary window: a click brings VoxtNew in front
	options.DisableClose = true
	window := newBoxNativeWindow(options)
	window.OnFileDrop(func(event *mygo.FileDropEvent) { actions.drop(event.Paths) })
	window.OnMove(actions.moved)
	return window
}

// rewriteBoxView draws the input box from its state, actions and local text.
func rewriteBoxView(context *ui.Context, state rewriteBoxViewState, actions rewriteBoxActions, local *rewriteBoxLocalUI) {
	context.SetTheme(sessionCardTheme(state.Palette, state.CardTint, state.DarkFace, state.BlackFace, true))
	defer context.Root().Background(ui.Transparent)
	hadPaste := local.paste != nil
	applyBoxPaste(local, state)
	if !hadPaste && local.text != state.Text {
		local.text = state.Text
	}
	root := ui.Column(context).Fill().Padding(layout.Pad)
	if context.Shortcut(0, ui.KeyEscape) {
		if card := actions.cardLocal().Card; card != nil && card.sessionAddOpen {
			card.sessionAddOpen = false
		} else if local.addOpen || local.moreOpen {
			local.addOpen, local.moreOpen = false, false
		} else {
			actions.escape()
		}
	}
	if state.TakeClipboard && actions.takeClipboard != nil {
		actions.takeClipboard(context.Services())
	}
	local.fit.begin()
	local.typing = false
	var moving bool
	root.Children(func() {
		face := voiceFace(context, ui.Column(context.Key("box-face")).DrawOver(func(_ *ui.Painter, r ui.Rect) {
			if !moving { // an animated intermediate height is not the content's height
				local.fit.end(r, actions.fit)
			}
		}).Fill().Padding(layout.CardPadTop-layout.Border, layout.CardPadX-layout.Border, layout.CardPadY-layout.Border).Gap(8), state.Radius, state.Alpha).DragWindow().ContextMenu(placeMenu(actions.resetPlace))
		_, moving = paperFace(context, face, &local.face, "ask", state.FaceWidth, state.FaceHeight, false, local.resizing, state.Motion)
		face.Children(func() {
			// The header is the same in every turn: the mode
			// chip and name, then the room, Try again after a failed send,
			// the ⋯ (boxMore) and the
			// card's one × (Escape in its tooltip). Speaking, sending,
			// stopping and the answer's way out live in the composer at the
			// foot (boxLastSlot).
			ui.Row(context).KeepFocus().Height(layout.CardHeadH).Shrink(0).Gap(layout.CardHeadGap).AlignItems(ui.Center).Children(func() {
				boxModeIcon(context, state.CanSwitch, actions.switchMode)
				if len(state.Sessions) != 0 {
					cardTitle(context, "Voxt").SingleLine()
				} else {
					cardTitle(context, i18n.T("Rewrite")).SingleLine()
				}
				ui.Box(context).Grow(1).MinWidth(0)
				// A failed send: Try again, as an icon, its reason in
				// the line under the header.
				if state.CanRetry && voiceIconButton(context.Key("box-retry"), i18n.T("Try again"), "", icons.Refresh, true) {
					actions.send()
				}
				boxMore(context, state, actions, local)
				if voiceIconButton(context.Key("box-close"), i18n.T("Close"), withKeys(i18n.T("Close"), "Esc"), icons.Close, true) {
					actions.close()
				}
			})
			sessionRow(context, state.Sessions, 0, actions.card, actions.cardLocal().Card, nil) // no rule under the header
			// Switching a chip can replace the editor during this draw.
			if !actions.current() {
				return
			}

			if state.Subtitle != "" {
				ui.Row(context).Shrink(0).Gap(6).AlignItems(ui.Center).Children(func() {
					if state.SubtitleError {
						ui.Icon(context, icons.DangerTriangle.Linear).Size(12, 12).TextColor(tok(context.Theme()).Warning).Shrink(0)
					}
					cardNote(context, state.Subtitle).Grow(1).MinWidth(0).SingleLine().Ellipsis("…").Tooltip(state.Subtitle)
					if state.NoticeActionLabel != "" && cardCapsule(context.Key("box-notice"), state.NoticeActionLabel, true) {
						actions.card.noticeAction(state.NoticeAction)
					}
				})
			}
			if state.ShowTip && len(state.Thumbnails) == 0 { // a picture needs the room
				ui.Row(context.Key("box-tip")).Shrink(0).Padding(6, 8, 6, 8).Gap(8).Radius(vRadiusControl).Background(tok(context.Theme()).Fill).AlignItems(ui.Center).Children(func() {
					cardNote(context, i18n.T("Speak or type what to do. Paste or drop images to go with it.")).Grow(1).MinWidth(0)
					if boxWordButton(context, "box-got-it", i18n.T("Got it")) {
						actions.dismissTip()
					}
				})
			}

			if boxFullImagePreview(context, state, local) {
				return
			}

			// The answer and the turns before it, as the answer card draws
			// them: the card is the same one from the shortcut on (wall 122).
			if state.Card != nil {
				boxConversation(context, state, actions, local)
				if boxAnswered(state) && !boxWriting(state) && !state.Recording {
					// Close under the answer it copies, its icon in line with the text.
					inset := float32(layout.CardBtn-layout.CardBtnIcon) / 2
					ui.Row(context).KeepFocus().Height(layout.CardBtn).Shrink(0).Margin(-14, 0, 0, -inset).Children(func() {
						card := state.Card
						icon := icons.Copy
						if card.Copied {
							icon = icons.CopyCheck
						}
						if voiceIconButton(context.Key("box-copy"), cardCopyLabel(card), card.CopyTooltip, icon, true) {
							actions.card.copyAnswer()
						}
						if card.CanInsert && !card.ReadOnly {
							label := i18n.T("Insert")
							if card.Replace {
								label = i18n.T("Replace")
							}
							if voiceIconButton(context.Key("box-insert"), label, label, icons.Import, true) {
								actions.card.insertAnswer()
							}
						}
					})
				}
			}

			// The text box stays at the card's foot: the list above it takes
			// the room left, empty before the first answer.
			inputs := ui.Scroll(context.Key("box-input-scroll")).MinHeight(0).MinWidth(0).TrackScroll(&local.inputScroll).
				DrawOver(func(_ *ui.Painter, r ui.Rect) { local.fit.inputs.shown = r.H })
			if !state.Conversation {
				inputs.Grow(1)
			}
			inputs.Children(func() {
				ui.Column(context).MinWidth(0).Gap(8).Draw(func(_ *ui.Painter, r ui.Rect) { local.fit.inputs.held = r.H }).Children(func() {
					// The quotes: the text selected when the shortcut
					// fired, as the model gets it first, and the pasted texts;
					// one alone shows two lines, several a line each, past
					// boxQuotesShown folded.
					quotes := boxQuoteCount(state)
					one, shown, folded := quotes == 1, 0, 0
					quote := func(key string, segment boxTextSegment, appName string, removeLabel string, remove func()) {
						if shown == boxQuotesShown && !local.expandedText["quotes"] {
							folded++
							return
						}
						shown++
						boxQuoteView(context, key, segment, state.ReadingFont, one, float32(state.FaceWidth), appName, local, removeLabel, remove)
					}
					if state.Selection != "" {
						quote("selection", state.SelectionBlock, state.SelectionAppName, i18n.T("Remove selected text"), actions.removeSelection)
					}
					defer func() {
						if folded > 0 {
							boxQuotesMore(context, folded, local)
						}
					}()
					for index, segment := range state.TextSegments {
						if segment.Pasted {
							quote("segment-"+strconv.Itoa(segment.ID), segment, "", i18n.T("Remove pasted text"), func() { actions.removeText(index) })
							continue
						}
						if local.segmentText == nil {
							local.segmentText = map[int]*string{}
						}
						text := local.segmentText[segment.ID]
						if text == nil {
							text = new(string)
							local.segmentText[segment.ID] = text
							*text = segment.Text
						}
						if !hadPaste && *text != segment.Text {
							*text = segment.Text
						}
						boxTextEditor(context, index, text, state, actions, local)
					}
				})
			})

			// The pictures stay reachable while earlier text inputs scroll.
			if len(state.Thumbnails) > 0 {
				ui.Row(context).KeepFocus().Shrink(0).Gap(8).AlignItems(ui.Start).Children(func() {
					for index, bitmap := range state.Thumbnails {
						info := boxImageInfo{Source: i18n.T("Image")}
						if index < len(state.ImageInfo) {
							info = state.ImageInfo[index]
						}
						var remove func()
						remove = actions.removeAutoImage
						if index < state.ManualImages {
							remove = func() { actions.remove(index) }
						}
						boxThumbView(context.Key(index), bitmap, info, remove, func() { local.previewImage = index + 1 })
					}
				})
			}

			if state.Limit {
				ui.Text(context, i18n.T("At most %d images", boxMaxImages)).FontSize(12).TextColor(tok(context.Theme()).Danger).Shrink(0)
			}

			// The trailing text box stays visible while earlier inputs
			// scroll: the composer, one field for speaking and typing.
			boxComposer(context, state, actions, local)
			cardResizeEdges(context, cardEdgeLeft|cardEdgeRight, actions.resize, actions.endResize, &local.resizing)
		})
	})
	if actions.current() {
		actions.textChanged(local.text)
		boxSendKeys(context, state, actions, local)
	}
}

// boxMenuOpen says whether a menu of the card is open, which Return is not for.
func boxMenuOpen(actions rewriteBoxActions, local *rewriteBoxLocalUI) bool {
	card := actions.cardLocal().Card
	return local.addOpen || local.moreOpen || card != nil && card.sessionAddOpen
}

// boxSendKeys are the text field's keys that send, while the keyboard is in
// the card and not in a text field. A button reached with Tab takes its own.
func boxSendKeys(context *ui.Context, state rewriteBoxViewState, actions rewriteBoxActions, local *rewriteBoxLocalUI) {
	if local.typing || boxMenuOpen(actions, local) {
		return
	}
	if state.EnterSends && context.Shortcut(0, ui.KeyEnter) || context.Shortcut(ui.Cmd, ui.KeyEnter) || context.Shortcut(ui.Ctrl, ui.KeyEnter) {
		local.previewImage = 0
		actions.send()
	}
}

// The task card labels the microphone. The Rewrite box keeps its compact icon.
func cardMicrophone(c *ui.Context, voice *cardVoiceState, start, stop string) bool {
	if voice.Recording {
		clicked := cardIconButton(c.Key("box-mic"), stop, stop, icons.Stop, true)
		cardWave(c, voice.Levels[:], voice.Wave, true, voice.Heard, voice.Motion, voice.Phase)
		return clicked
	}
	if start != "" {
		return cardCapsuleWithIcon(c.Key("box-mic"), start, voice.CanSpeak, &icons.VoxtTranscribe)
	}
	return cardIconButton(c.Key("box-mic"), i18n.T("Speak"), withKeys(i18n.T("Speak"), voice.SpeakKeys), icons.VoxtTranscribe, voice.CanSpeak)
}

func boxClipboardEditor(state rewriteBoxViewState, local *rewriteBoxLocalUI) (index, start, end int) {
	index, start, end = -1, len([]rune(local.text)), len([]rune(local.text))
	if !local.editorActive {
		return index, start, end
	}
	start, end = local.editorStart, local.editorEnd
	for segmentIndex, segment := range state.TextSegments {
		if segment.ID == local.editorID {
			return segmentIndex, start, end
		}
	}
	return index, start, end
}

func applyBoxPaste(local *rewriteBoxLocalUI, state rewriteBoxViewState) {
	paste := local.paste
	if paste == nil {
		return
	}
	local.paste = nil
	before, after := paste.prefix, paste.suffix
	current := local.text
	if paste.index >= 0 {
		current = *local.segmentText[state.TextSegments[paste.index].ID]
	}
	inserted := ""
	if current != paste.original && strings.HasPrefix(current, before) && strings.HasSuffix(current, after) {
		inserted = current[len(before) : len(current)-len(after)]
	}
	local.pasteCaret = utf8.RuneCountInString(inserted)
	if paste.index == -1 {
		local.text = inserted + paste.suffix
		local.pasteFocusID = -1
		return
	}
	originalID := state.TextSegments[paste.index].ID
	*local.segmentText[originalID] = paste.prefix
	local.pasteFocusID = originalID
	if paste.suffixID == -2 {
		local.pasteFocusID = state.TextSegments[paste.index+2].ID
		local.segmentText[local.pasteFocusID] = new(string)
		*local.segmentText[local.pasteFocusID] = inserted + paste.suffix
	} else {
		*local.segmentText[originalID] = paste.prefix + inserted
	}
}

func boxTextEditor(context *ui.Context, index int, text *string, state rewriteBoxViewState, actions rewriteBoxActions, local *rewriteBoxLocalUI) {
	key := "box-text-" + strconv.Itoa(index)
	textArea := readingFont(ui.TextAreaBase(context.Key(key), text).
		Label(i18n.T("More text for the rewrite")).
		Placeholder(state.EditorPlaceholder).
		Lines(1, 4).FontSize(layout.CardTextSize).TextColor(ovCardText(context)), state.ReadingFont)
	if index == -1 {
		// The composer's field (boxComposer draws its face).
		textArea.Lines(2, boxHeardMax).Padding(6, 8, 6, 8)
	}
	changed := func() {
		if index == -1 {
			actions.textChanged(*text)
			return
		}
		actions.segmentChanged(index, *text)
	}
	textArea.OnTextKey(func(key ui.TextKey) bool {
		switch {
		case key.Key == ui.KeyEnter && (key.Mods == ui.Cmd || key.Mods == ui.Ctrl || key.Mods == 0 && state.EnterSends):
			if !boxMenuOpen(actions, local) {
				changed()
				actions.send()
			}
			return true
		case key.Key == ui.KeyV && key.Mods == ui.Cmd:
			return actions.paste(context.Services())
		}
		return false
	})
	editorID := index
	if index >= 0 {
		editorID = state.TextSegments[index].ID
	}
	start, end := textArea.TextSelection()
	if textArea.Focused() {
		local.typing = true
		local.editorID, local.editorStart, local.editorEnd = editorID, start, end
		local.editorActive = true
	}
	if local.pasteFocusID == editorID {
		start, end = local.pasteCaret, local.pasteCaret
	}
	textArea.OnPaste(func(paste string) bool {
		if actions.paste(context.Services()) {
			return true // a picture, or an image file copied in Finder whose name is the text
		}
		original := *text
		if local.paste != nil {
			applyBoxPaste(local, actions.viewState())
			state = actions.viewState()
			focusID := local.pasteFocusID
			if focusID == -1 {
				index, original = -1, local.text
			} else {
				for segmentIndex, segment := range state.TextSegments {
					if segment.ID == focusID {
						index, original = segmentIndex, *local.segmentText[focusID]
						break
					}
				}
			}
			start, end = local.pasteCaret, local.pasteCaret
		}
		if len(paste) > boxMaxTextBytes {
			actions.pasteText(index, paste, start, end)
			return true
		}
		if !actions.pasteText(index, paste, start, end) {
			return false
		}
		suffixID := -1
		if index >= 0 {
			suffixID = -2 // every earlier-segment paste creates a typed suffix
		}
		local.paste = &boxPasteUI{index: index, original: original, prefix: string([]rune(original)[:start]), suffix: string([]rune(original)[end:]), suffixID: suffixID, start: start, end: end}
		return true
	})
	if local.pasteFocusID == editorID {
		textArea.Focus()
		textArea.SetTextSelection(local.pasteCaret, local.pasteCaret)
		local.pasteFocusID, local.pasteCaret = 0, 0
	} else if index == -1 && state.FocusText {
		textArea.Focus()
		actions.focused()
	}
	changed()
}

// boxThumbView is one picture's thumbnail, with a full-size preview
// (which names its source and pixel size) on click and a remove
// button over the corner.
func boxThumbView(context *ui.Context, bitmap *ui.Bitmap, info boxImageInfo, remove func(), preview func()) {
	label := i18n.T("Remove this image")
	ui.Column(context).Width(boxThumb + 12).Shrink(0).Gap(3).Children(func() {
		ui.Box(context).Width(boxThumb).Height(boxThumb).Shrink(0).Children(func() {
			previewLabel := i18n.T("Preview %s", info.Source)
			if ui.ButtonBase(context.Key("preview")).Width(boxThumb).Height(boxThumb).Radius(6).Label(previewLabel).Tooltip(previewLabel).Children(func() {
				if bitmap != nil {
					ui.Image(context, bitmap).Width(boxThumb).Height(boxThumb).Fit(ui.Cover).Radius(6)
				} else {
					ui.Box(context).Width(boxThumb).Height(boxThumb).Radius(6).Background(ovInk(context, 0.1))
				}
			}).Clicked() {
				preview()
			}
			if remove != nil {
				if ui.ButtonBase(context.Key("rm")).Absolute().Top(-4).Right(-4).Size(16, 16).Radius(8).Center().
					Background(ui.RGBA(0, 0, 0, 0.85)).Border(1, ui.RGBA(255, 255, 255, 0.24)).Label(label).Tooltip(label).
					Children(func() {
						ui.Icon(context, icons.Close.Linear).Size(9, 9).TextColor(ui.RGBA(255, 255, 255, 0.94))
					}).Clicked() {
					remove()
				}
			}
		})
	})
}

// boxConversation draws the answer card's blocks (the conversation, the
// answer being written) in the Rewrite card, scrolling under its fixed
// height.
func boxConversation(context *ui.Context, state rewriteBoxViewState, actions rewriteBoxActions, local *rewriteBoxLocalUI) {
	card, count := state.Card, sessionCardBlockCount(state.Card)
	// The last chunk can arrive with Done. Follow it only when the
	// reader was already at the bottom during streaming.
	streaming := card.Writing || count > 0 && sessionCardBlockAt(card, count-1).Live
	follow := (streaming || local.turnStreaming) && local.turnScroll.Y >= local.turnScroll.MaxY-2
	local.turnStreaming = streaming
	if key := card.ID + "/" + strconv.Itoa(count); key != local.turnsKey || follow {
		local.turnsKey, local.turnScroll.Y = key, math.MaxFloat32 // the newest turn is in view
	}
	overlayLocal := actions.cardLocal()
	overlayLocal.Card.selection = ""
	turns := ui.Scroll(context.Key("box-turns")).Grow(1).MinHeight(0).MinWidth(0).TrackScroll(&local.turnScroll)
	cardFade(context, turns, state.Alpha, func(r ui.Rect) float32 {
		local.fit.turns.shown = r.H
		return local.turnScroll.MaxY - local.turnScroll.Y
	})
	turns.Children(func() {
		ui.Column(context).Padding(0, layout.CardInset, 0, 0).Draw(func(_ *ui.Painter, r ui.Rect) { local.fit.turns.held = min(r.H, state.TurnsMax) }).Children(func() {
			for index := range count {
				if block := sessionCardBlockAt(card, index); boxWaiting(block) {
					boxGlow(context.Key(index), state.Motion, state.Phase)
					continue
				}
				cardBlockView(context.Key(index), state.CardSessionID, card, sessionCardBlockAt(card, index), index, state.CardWidth, state.ReadingFont, state.Motion, actions.card, overlayLocal, actions.cardMeasured)
			}
		})
	})
}

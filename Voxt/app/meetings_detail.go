package main

// Meeting detail view: summary, follow-ups, export and transcript.

import (
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

type meetingDetailLocalUI struct {
	question string
	tab      int // meetingSummaryTab or meetingTranscriptTab
	tabSet   bool
	query    string
	find     finder
	// nil when closed. Track edits only: new names may arrive while the panel is open.
	names   map[string]string
	segList ui.ListState
	// loadingSince is when the detail began loading (loadingShows).
	loadingSince time.Time
}

const (
	meetingSummaryTab = iota
	meetingTranscriptTab
)

// meetingPage is one meeting: its summary and questions, or its transcript, with the recording's player over them. Back in the bar returns to the list.
func meetingPage(c *ui.Context, view *meetingsViewState, actions meetingsActions, local *meetingsLocalUI) {
	t := c.Theme()
	state := view.Detail
	if local.detail == nil {
		local.detail = &meetingDetailLocalUI{}
	}
	detail := local.detail
	if !detail.tabSet && !state.Loading {
		detail.tabSet = true
		if state.Live || state.HasTranscript && !state.Summary.Present && !state.Summary.Pending && state.Summary.Draft == nil {
			detail.tab = meetingTranscriptTab
		}
	}
	query := strings.TrimSpace(detail.query)
	hits := findHits(query, len(state.Segments), func(index int) []string {
		return []string{state.Segments[index].Text, state.Segments[index].Translation}
	})
	if detail.find.advance(hits[len(state.Segments)]) {
		row, _ := rowOf(hits, detail.find.cur)
		detail.segList.ScrollIntoView(row)
	}
	topBar(c, state.Title, state.Meta, func() {
		if state.HasTranscript {
			detail.find.count(c, query, hits[len(state.Segments)])
			if detail.find.field(c, "mt-find", &detail.query, i18n.T("Search this meeting"), px(t, 190)).Changed() && strings.TrimSpace(detail.query) != "" {
				detail.tab = meetingTranscriptTab
			}
		}
		if !state.Loading {
			meetingMoreMenu(c, state, actions, local)
		}
		if state.Stopped {
			if primaryButton(c.Key("mt-keep"), i18n.T("Continue recording")).Shrink(0).Clicked() {
				actions.keepMeetingRecording()
			}
		} else if state.Live && primaryButton(c.Key("mt-end"), i18n.T("Stop and save")).Shrink(0).Clicked() {
			actions.requestMeetingFinish()
		}
	})
	column := ui.Column(c).FillWidth().MaxWidth(px(t, meetingPageMaxW)).AlignSelf(ui.Center).Grow(1).MinHeight(0).
		Padding(px(t, 22), px(t, pagePadX), px(t, sp6)).Gap(px(t, sp3)).Label(i18n.T("Meeting details"))
	column.Children(func() {
		if state.Loading {
			if loadingShows(c, &detail.loadingSince) {
				caption(c, i18n.T("Loading…"))
			}
			return
		}
		if state.Error != "" {
			notice(c, "mt-detail-err", noticeError, i18n.T("Could not read the meeting."), state.Error, nil, nil)
			return
		}
		meetingProgress(c, state, actions)
		meetingContextRow(c, i18n.T("Context"), i18n.T("Context for this meeting"), i18n.T("Topic, names and terms, used with your dictionary"), state.Context, func() { local.context.edit(state.ID) })
		ui.Row(c).Wrap().GapX(px(t, 10)).GapY(px(t, 6)).AlignItems(ui.Center).Shrink(0).Children(func() {
			tabs(c, "mt-tab", i18n.T("Meeting details"), &detail.tab, i18n.T("Summary"), i18n.T("Transcript"))
			ui.Spacer(c)
			if !state.Live {
				meetingPlaybackBar(c, state.Playback, state.ID, actions)
			}
		})
		if detail.tab == meetingSummaryTab {
			pageScroll(c, "mt-summary-scroll").Grow(1).MinHeight(0).Children(func() {
				groupCard(c).Shrink(0).Padding(px(t, 16), px(t, 18)).Gap(px(t, 16)).Children(func() {
					meetingSummaryCard(c, state, actions, detail)
				})
			})
			return
		}
		meetingTranscriptCard(c, state, query, detail, actions)
	})
}

// meetingMoreMenu is what else can be done with a meeting.
func meetingMoreMenu(c *ui.Context, state *meetingDetailViewState, actions meetingsActions, local *meetingsLocalUI) {
	moreMenu(c.Key("mt-more"), i18n.T("More"), func(menu *ui.Menu) {
		if len(state.Voices) > 0 && menu.Item(i18n.T("Name speakers…")).Chosen() {
			local.detail.tab, local.detail.names = meetingTranscriptTab, map[string]string{}
		}
		if state.Live { // the rest is for a meeting that ended
			if menu.Item(i18n.T("Dictionary…")).Chosen() {
				actions.openMeetingDictionary()
			}
			return
		}
		if state.CanFillSpeakers && menu.Item(i18n.T("Fill missing speaker labels…")).Chosen() {
			actions.meetingFillSpeakers(state.ID)
		}
		if state.CanUseLLM && menu.Item(i18n.T("Regenerate summary")).Chosen() {
			local.detail.tab = meetingSummaryTab
			actions.regenerateMeetingSummary(state.ID)
		}
		menu.Separator()
		if state.CanReprocess && menu.Item(i18n.T("Reprocess with the speech model")).Chosen() {
			if state.CanReprocessSpeech {
				actions.meetingReprocessSpeech(state.ID)
			} else {
				actions.meetingReprocess(state.ID)
			}
		}
		if state.CanCorrect && menu.Item(i18n.T("Correct with the language model")).Chosen() {
			actions.meetingCorrect(state.ID)
		}
		if menu.Item(i18n.T("Dictionary…")).Chosen() {
			actions.openMeetingDictionary()
		}
		menu.Separator()
		if state.Summary.Present || state.HasTranscript {
			menu.Submenu(i18n.T("Export…"), func(sub *ui.Menu) {
				if state.Summary.Present && sub.Item(i18n.T("Export summary")).Chosen() {
					actions.saveMeetingExport(state.ID, meetingExportSummary)
				}
				if state.HasTranscript && sub.Item(i18n.T("Export .txt…")).Chosen() {
					actions.saveMeetingExport(state.ID, meetingExportText)
				}
				if state.HasTranscript && sub.Item(i18n.T("Export Markdown…")).Chosen() {
					actions.saveMeetingExport(state.ID, meetingExportMarkdown)
				}
			})
		}
		if state.CanRevealAudio && menu.Item(i18n.Platform("Show in Finder", "Show in File Explorer")).Chosen() {
			actions.showMeetingInFinder(state.ID)
		}
		menu.Separator()
		if menu.Item(i18n.T("Delete meeting…")).Disabled(state.DeleteDisabled).Chosen() {
			local.delID = state.ID
		}
	}).Shrink(0)
}

// meetingProgress is what the app is still doing with the meeting, or that it was left unfinished.
func meetingProgress(c *ui.Context, state *meetingDetailViewState, actions meetingsActions) {
	if state.Filling {
		meetingWorkRow(c, i18n.Platform("Checking speaker labels on this Mac…", "Checking speaker labels on this PC…"), nil)
	}
	if state.Correcting {
		meetingWorkRow(c, i18n.T("Correcting the transcript with the language model…"), nil)
	}
	if state.Working != nil && state.Working.Doing == "finishing" {
		meetingWorkRow(c, i18n.T("Finishing the meeting…"), state.Working)
	}
	if state.CanContinue {
		t := c.Theme()
		groupCard(c).Shrink(0).Children(func() {
			ui.Row(c.Key("mt-unfinished")).Gap(px(t, sp3)).Padding(px(t, 10), px(t, 12), px(t, 10), px(t, 14)).AlignItems(ui.Center).Children(func() {
				ui.Icon(c, icons.DangerTriangle.Linear).Size(px(t, 16), px(t, 16)).TextColor(tok(t).Warning).Shrink(0)
				rowText(c).Grow(1).Gap(px(t, 2)).Children(func() {
					ui.Text(c, i18n.T("This meeting didn’t finish"))
					caption(c, i18n.T("Voxt quit while recording, or could not finish processing it. The end of the transcript and the summary are missing"))
				})
				if primaryButton(c.Key("mt-continue"), i18n.T("Continue processing")).Shrink(0).Clicked() {
					actions.continueMeeting(state.ID)
				}
			})
		})
	}
}

// meetingSummaryCard is the summary, its to-dos, and the questions asked about the meeting.
func meetingSummaryCard(c *ui.Context, state *meetingDetailViewState, actions meetingsActions, detail *meetingDetailLocalUI) {
	t := c.Theme()
	k := tok(t)
	writing := i18n.T("Writing the summary")
	switch {
	case state.Summary.Present:
		copyBlock(c, "mt-sum", i18n.T("Copy summary"), func() { actions.copyMeetingSummary(state.ID) }, func() {
			if title := state.Summary.Title; title != "" {
				readingFont(summaryTitle(c, title).Selectable(), state.ReadingFont)
			}
			if body := state.Summary.Body; body != "" {
				readingFont(meetingSummaryText(c, body, state.Summary.BodyParts).FontSize(px(t, fsBody)).LineHeight(1.65).Selectable(), state.ReadingFont)
			}
			if takeaways := state.Summary.Takeaways; len(takeaways) > 0 {
				caption(c, i18n.T("Key takeaways")).FontWeight(600).Margin(px(t, 6), 0, 0)
				meetingSummaryList(c, "mt-takeaway", takeaways, state.Summary.TakeawayParts, state.ReadingFont, func() {
					statusDot(c, k.Text3).Margin(px(t, 6), px(t, 4), 0)
				})
			}
		})
		meetingTodos(c, state.Summary.Todos, state.Summary.TodoParts, state.ReadingFont, actions)
		if state.Working != nil && state.Working.Doing == "summary" {
			meetingWorkRow(c, writing, state.Working)
		}
	case state.Summary.Draft != nil:
		if state.Summary.Draft.Title != "" {
			readingFont(summaryTitle(c, state.Summary.Draft.Title), state.ReadingFont)
		}
		if state.Summary.Draft.Body != "" {
			readingFont(ui.RichText(c, fadeTail(state.Summary.Draft.Body, k.Text)...).FontSize(px(t, fsBody)).LineHeight(1.65), state.ReadingFont)
		}
		if state.Summary.Pending {
			meetingWorkRow(c, writing, state.Working)
		}
	case state.Summary.Pending:
		meetingWorkRow(c, writing, state.Working)
	case state.Live:
		ui.Text(c, i18n.T("The summary is written when the meeting ends. Until then, the transcript updates as people talk")).TextColor(k.Text2)
	case state.CanContinue:
		ui.Text(c, i18n.T("No summary yet. Continue processing to finish the transcript and write it")).TextColor(k.Text2)
	case !state.CanUseLLM:
		ui.Row(c).Gap(px(t, sp3)).AlignItems(ui.Center).Children(func() {
			ui.Text(c, i18n.T("Connect an LLM service to get a summary and ask questions")).TextColor(k.Text2).Grow(1).MinWidth(0)
			if ui.Button(c.Key("mt-open-llm"), i18n.T("Set up…")).Shrink(0).Clicked() {
				actions.openMeetingLanguageModels()
			}
		})
		return
	default:
		ui.Row(c).Gap(px(t, sp3)).AlignItems(ui.Center).Children(func() {
			ui.Text(c, i18n.T("No summary yet")).TextColor(k.Text2).Grow(1).MinWidth(0)
			if state.HasTranscript && ui.Button(c.Key("mt-regen"), i18n.T("Write the summary")).Shrink(0).Clicked() {
				actions.regenerateMeetingSummary(state.ID)
			}
		})
	}
	if !state.CanUseLLM || !state.HasTranscript {
		return
	}
	asked := func(index int, user bool, text string) {
		ui.Row(c.Key(fmt.Sprintf("mt-chat-%d", index))).Gap(px(t, 10)).AlignItems(ui.Start).Children(func() {
			name := i18n.T("Answer")
			if user {
				name = i18n.T("You asked")
			}
			caption(c, name).FontWeight(600).TextColor(k.AccentInk).Width(px(t, 76)).Shrink(0).Margin(px(t, 1), 0, 0)
			readingFont(ui.Text(c, text).Grow(1).MinWidth(0).Selectable(), state.ReadingFont)
		})
	}
	for index, message := range state.Chat {
		asked(index, message.User, message.Text)
	}
	if state.DraftAnswer != "" {
		asked(len(state.Chat), false, state.DraftAnswer)
	} else if state.Answering {
		caption(c, i18n.T("Answering…"))
	}
	ui.Row(c).Gap(px(t, 6)).AlignItems(ui.Center).Children(func() {
		input := ui.TextInput(c.Key("mt-followup"), &detail.question).Placeholder(i18n.T("Ask about this meeting")).Label(i18n.T("Ask about this meeting")).Grow(1).MinWidth(0)
		question := strings.TrimSpace(detail.question)
		off := state.Answering || question == ""
		if primaryButton(c.Key("mt-ask"), i18n.X("a question", "Ask")).Label(i18n.T("Send question")).Disabled(off).Clicked() || input.Submitted() && !off {
			actions.askMeetingFollowUp(state.ID, question)
		}
	})
}

// copyBlock is text with Copy at its corner, under the pointer or with the keyboard's focus.
func copyBlock(c *ui.Context, key, label string, copyText, body func()) {
	t := c.Theme()
	block := ui.Column(c.Key(key)).Gap(px(t, 6)).Padding(0, px(t, 26), 0, 0)
	block.Children(func() {
		body()
		b := iconButtonSized(c.Key("copy"), icons.Copy, label, 22, 13).Absolute().Right(0).Top(0)
		if !block.Hovered() && !b.Focused() {
			b.Opacity(0)
		}
		if b.Clicked() {
			copyText()
		}
	})
}

// meetingTranscriptCard is who spoke, their names, and every line said.
func meetingTranscriptCard(c *ui.Context, state *meetingDetailViewState, query string, detail *meetingDetailLocalUI, actions meetingsActions) {
	t := c.Theme()
	k := tok(t)
	groupCard(c).Shrink(1).MinHeight(0).Children(func() {
		ui.Row(c).Wrap().GapX(px(t, 14)).GapY(px(t, sp1)).AlignItems(ui.Center).Shrink(0).Padding(px(t, sp3), px(t, 18), px(t, 6)).Children(func() {
			seen := map[string]bool{}
			for _, segment := range state.Segments {
				if state.NoSpeakers || seen[segment.SpeakerID] || segment.Speaker == "" {
					continue
				}
				seen[segment.SpeakerID] = true
				ui.Row(c.Key("mt-who-" + segment.SpeakerID)).Gap(px(t, 6)).AlignItems(ui.Center).Children(func() {
					ui.Box(c).Size(px(t, 7), px(t, 7)).Radius(px(t, 4)).Background(speakerColor(segment.SpeakerID, t.Dark)).Shrink(0)
					ui.Text(c, segment.Speaker).FontSize(px(t, 12)).SingleLine()
				})
			}
			if len(state.Voices) > 0 && detail.names == nil && ui.Button(c.Key("mt-name"), i18n.T("Name speakers")).Clicked() {
				detail.names = map[string]string{}
			}
			ui.Spacer(c)
			if state.HasTranscript && iconButton(c.Key("mt-copy"), icons.Copy, i18n.T("Copy transcript")).Clicked() {
				actions.copyMeetingTranscript(state.ID)
			}
		})
		if detail.names != nil && len(state.Voices) > 0 {
			meetingNamingPanel(c, *state, actions, detail)
		}
		if state.SpeakerHelp {
			ui.Row(c).Gap(px(t, sp3)).AlignItems(ui.Center).Padding(0, px(t, 18), px(t, sp2)).Shrink(0).Children(func() {
				caption(c, i18n.T("Download MOSS-Transcribe-Diarize to tell the other speakers apart after a meeting")).Grow(1).MinWidth(0)
				if ui.Button(c.Key("mt-open-speakers"), i18n.T("Open Models")).Shrink(0).Clicked() {
					actions.openMeetingSpeechModels()
				}
			})
		}
		if len(state.Segments) == 0 {
			empty := i18n.T("No transcript yet")
			if state.Live {
				empty = i18n.T("Listening. The first words show up here")
			}
			ui.Text(c, empty).TextColor(k.Text2).Padding(0, px(t, 18), px(t, 16))
			return
		}
		list := ui.List(c.Key("mt-detail"), &detail.segList, len(state.Segments)).Grow(1).Shrink(1).MinHeight(0).Padding(0, px(t, sp2), px(t, 10)).Label(i18n.T("Transcript")).
			ItemKey(func(index int) any { return state.Segments[index].Key })
		list.Rows(func(row ui.ListRow) {
			segment := state.Segments[row.Index]
			if state.Untranslated {
				segment.Translation = ""
			}
			if state.NoSpeakers {
				segment.Speaker = ""
			}
			meetingSegment(c, segment, query, state.Playback.Highlight, state.ID, state.ReadingFont, state.Live && row.Index == len(state.Segments)-1, actions)
		})
	})
}

// meetingWorkRow: a spinner, what the app is doing, and the time since the
// meeting ended, ticking each second.
func meetingWorkRow(c *ui.Context, label string, work *meetingWork) {
	t := c.Theme()
	colors := tok(t)
	ui.Row(c.Key("mt-working")).Gap(px(t, sp2)).AlignItems(ui.Center).Children(func() {
		ui.Spinner(c).Size(px(t, 16), px(t, 16))
		ui.Text(c, label).TextColor(colors.Text3)
		if work != nil && !work.Since.IsZero() {
			took := c.Now().Sub(work.Since)
			ui.Text(c, fmt.Sprintf("%d:%02d", int(took.Minutes()), int(took.Seconds())%60)).TextColor(colors.Text3).FontFeatures("tnum")
			c.After(time.Second - took%time.Second)
		}
		if work != nil && work.Percent > 0 {
			ui.Text(c, fmt.Sprintf("%d%%", work.Percent)).TextColor(colors.Text3).FontFeatures("tnum")
		}
	})
}

// summaryTitle is a summary's title, a step larger than its body.
func summaryTitle(c *ui.Context, title string) ui.Element {
	return ui.Text(c, title).FontWeight(600).FontSize(c.Theme().FontSize * 1.15)
}

// meetingTodos lists a summary's to-dos; nothing with none.
func meetingTodos(c *ui.Context, todos []string, parts [][]meetingTextPart, font string, actions meetingsActions) {
	n := slices.Index(todos, "")
	if n < 0 {
		n = len(todos)
	}
	if n == 0 {
		return
	}
	t := c.Theme()
	colors := tok(t)
	copyBlock(c, "mt-todos", i18n.T("Copy to-dos"), func() { actions.copyHistoryText("- " + strings.Join(todos[:n], "\n- ")) }, func() {
		caption(c, i18n.T("To-dos")).FontWeight(600)
		meetingSummaryList(c, "mt-todo", todos[:n], parts, font, func() {
			ui.Icon(c, icons.CheckCircle.Linear).Size(px(t, 14), px(t, 14)).TextColor(colors.Accent).Shrink(0).Margin(px(t, 2), 0, 0, 0)
		})
	})
}

// meetingSummaryList is a summary's items, one to a line, each after a mark.
func meetingSummaryList(c *ui.Context, key string, items []string, parts [][]meetingTextPart, font string, mark func()) {
	for index, item := range items {
		ui.Row(c.Key(fmt.Sprintf("%s-%d", key, index))).Gap(px(c.Theme(), sp2)).AlignItems(ui.Start).Children(func() {
			mark()
			var runs []meetingTextPart
			if index < len(parts) {
				runs = parts[index]
			}
			readingFont(meetingSummaryText(c, item, runs).Grow(1).MinWidth(0).Selectable(), font)
		})
	}
}

// summaryFadeRunes is how many of a draft's newest runes fade in.
const summaryFadeRunes = 24

// fadeTail is text as spans in color, its last summaryFadeRunes runes
// fading in: the newest the faintest.
func fadeTail(text string, color ui.Color) []ui.Span {
	r := []rune(text)
	from := max(0, len(r)-summaryFadeRunes)
	spans := []ui.Span{{Text: string(r[:from]), Color: color}}
	for i := from; i < len(r); i++ {
		fresh := float32(i-from+1) / float32(len(r)-from) // 1 for the newest
		spans = append(spans, ui.Span{Text: string(r[i]), Color: color.Alpha(1 - 0.85*fresh)})
	}
	return spans
}

// meetingNamingPanel names each voice once; the whole transcript, the
// overlay and later summaries use the names. It works during the meeting too.
func meetingNamingPanel(c *ui.Context, state meetingDetailViewState, actions meetingsActions, detail *meetingDetailLocalUI) {
	t := c.Theme()
	colors := tok(t)
	ui.Column(c.Key("mt-naming")).Margin(0, px(t, sp4), px(t, 10)).Padding(px(t, sp3), px(t, 14)).Radius(px(t, 8)).Background(colors.RowHover).Gap(px(t, sp2)).Shrink(0).Children(func() {
		caption(c, i18n.T("Name each voice. The whole transcript and summary use the names"))
		for _, voice := range state.Voices {
			name, edited := detail.names[voice.ID]
			if !edited {
				name = voice.Name
			}
			ui.Row(c.Key("mt-voice-" + voice.ID)).Gap(px(t, sp2)).AlignItems(ui.Center).Children(func() {
				ui.Text(c, voice.Label).FontSize(px(t, fsCaption)).FontWeight(600).TextColor(speakerColor(voice.ID, t.Dark)).Width(px(t, 72)).Shrink(0).SingleLine()
				ui.TextInput(c.Key("mt-voice-name-"+voice.ID), &name).Placeholder(i18n.T("Type a name")).Width(px(t, 180)).Shrink(0)
				ui.Text(c, voice.Sample).FontSize(px(t, fsCaption)).TextColor(colors.Text3).Grow(1).MinWidth(0).SingleLine().Ellipsis("…")
			})
			if name == voice.Name {
				delete(detail.names, voice.ID)
			} else {
				detail.names[voice.ID] = name
			}
		}
		ui.Row(c).Gap(px(t, sp2)).Children(func() {
			if primaryButton(c.Key("mt-names-save"), i18n.T("Save names")).Clicked() {
				changed := map[string]string{}
				for _, voice := range state.Voices {
					if typed, edited := detail.names[voice.ID]; edited && strings.TrimSpace(typed) != voice.Name {
						changed[voice.ID] = strings.TrimSpace(typed)
					}
				}
				detail.names = nil
				if len(changed) > 0 {
					actions.renameMeetingSpeakers(state.ID, changed)
				}
			}
			if ui.Button(c.Key("mt-names-cancel"), i18n.T("Cancel")).Clicked() {
				detail.names = nil
			}
		})
	})
}

// meetingSummaryText shows summary text with each mentioned speaker's name in
// that speaker's colour.
func meetingSummaryText(c *ui.Context, text string, parts []meetingTextPart) ui.Element {
	if len(parts) == 0 {
		return ui.Text(c, text)
	}
	t := c.Theme()
	spans := make([]ui.Span, 0, len(parts))
	for _, part := range parts {
		span := ui.Span{Text: part.Text}
		if part.Speaker != "" {
			span.Color, span.Weight = speakerColor(part.Speaker, t.Dark), 600
		}
		spans = append(spans, span)
	}
	return ui.RichText(c, spans...).Label(text)
}

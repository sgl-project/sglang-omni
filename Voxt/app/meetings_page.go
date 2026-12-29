package main

// The Meetings page: the meetings by day, and one meeting opened over
// the list (meetings_detail.go).

import (
	"strings"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

// meetingPageMaxW is the widest the list and a meeting grow.
const meetingPageMaxW = 860 + 2*pagePadX

type meetingsLocalUI struct {
	query  string
	page   int
	find   finder
	delID  string
	detail *meetingDetailLocalUI
	// context is the sheet of a meeting's context (meeting_context.go).
	context labSheetUI
	// importing is the recording being imported; importNo* open prerequisites.
	importing        *meetingImport
	importNoMTD      bool
	importNoHistory  bool
	importNoLanguage bool
}

func meetingsPage(c *ui.Context, state *meetingsViewState, actions meetingsActions, local *meetingsLocalUI) {
	t := c.Theme()
	if state.Detail != nil {
		meetingPage(c, state, actions, local)
		return
	}
	query := strings.TrimSpace(local.query)
	hits := make([]int, len(state.Items)+1)
	if query != "" {
		hits = findHits(query, len(state.Items), func(index int) []string {
			if row := state.Items[index].Meeting; row != nil {
				return []string{row.Title, row.Snippet}
			}
			return nil
		})
	}
	scrollTo := -1
	current, currentAt := rowOf(hits, local.find.cur)
	if local.find.advance(hits[len(state.Items)]) {
		current, currentAt = rowOf(hits, local.find.cur)
		scrollTo = current
	}
	topBar(c, i18n.T("Meetings"), i18n.T("Records both sides of a call, then writes the summary"), func() {
		if state.MeetingCount == 0 && local.query == "" && local.page == 0 && !state.Active {
			return // the empty page has Start meeting
		}
		if state.MeetingCount > 0 || local.query != "" || local.page > 0 {
			if hits[len(state.Items)] > 0 {
				local.find.count(c, query, hits[len(state.Items)])
			}
			if local.find.field(c, "meetings-search", &local.query, i18n.T("Search meetings"), px(t, 190)).Changed() {
				actions.searchMeetings(local.query)
			}
		}
		if ghostButton(c.Key("mt-import"), i18n.T("Import recording…")).Shrink(0).Disabled(state.Active || local.importing != nil).Clicked() {
			actions.meetingImport()
		}
		if state.SettingsAvailable && iconButton(c.Key("mt-settings"), icons.Tuning2, i18n.T("Meeting settings")).Shrink(0).Clicked() {
			actions.navigate("/settings/meetings")
		}
		if state.Stopped {
			if primaryButton(c.Key("mt-keep"), i18n.T("Continue recording")).Shrink(0).Clicked() {
				actions.keepMeetingRecording()
			}
		} else if state.Active {
			if primaryButton(c.Key("mt-end"), i18n.T("Stop and save")).Shrink(0).Clicked() {
				actions.requestMeetingFinish()
			}
		} else if primaryButton(c.Key("mt-start"), i18n.T("Start meeting")).Shrink(0).Clicked() {
			actions.startMeeting()
		}
	})
	if local.importing != nil {
		ui.Column(c).Padding(0, px(t, sp6), px(t, sp3)).Shrink(0).Children(func() {
			meetingImportRow(c, local.importing)
		})
	}
	if state.Read && state.Error == "" && state.MeetingCount == 0 {
		pageColumn(c).Grow(1).Children(func() {
			meetingsEmpty(c, state, local, actions)
		})
		return
	}
	pageScroll(c, "meetings-scroll").Grow(1).MinHeight(0).Children(func() {
		pageColumn(c).MaxWidth(px(t, meetingPageMaxW)).Gap(px(t, 14)).Children(func() {
			if state.Error != "" {
				notice(c, "mt-err", noticeError, i18n.T("Could not read the meetings."), state.Error, func() {
					if ghostButton(c.Key("mt-retry"), i18n.T("Try again")).Clicked() {
						actions.loadMeetings()
					}
				}, nil)
			}
			meetingContextRow(c, i18n.T("Context for the next meeting"), i18n.T("Context for the next meeting"), i18n.T("Topic, names and terms to listen for"), state.NextContext, func() { local.context.edit(nextMeetingContextID) })
			for from := 0; from < len(state.Items); {
				to := from + 1
				for to < len(state.Items) && state.Items[to].Meeting != nil {
					to++
				}
				ui.Column(c.Key(state.Items[from].Key)).Shrink(0).Children(func() {
					listTitle(c, state.Items[from].Heading)
					groupCard(c).Padding(px(t, sp1)).Children(func() {
						for index := from + 1; index < to; index++ {
							at := -1
							if index == current {
								at = currentAt
							}
							row := meetingRow(c, state.Items[index].Meeting, query, at, actions)
							if index == scrollTo {
								row.ScrollIntoView()
							}
						}
					})
				})
				from = to
			}
			if local.page > 0 || state.HasMore {
				meetingsPager(c, state, actions, local)
			}
		})
	})
}

func meetingsEmpty(c *ui.Context, state *meetingsViewState, local *meetingsLocalUI, actions meetingsActions) {
	if query := strings.TrimSpace(local.query); query != "" {
		emptyState(c, icons.Magnifer, i18n.T("Nothing matches “%s”", query), "", func() {
			if ghostButton(c.Key("meetings-clear"), i18n.T("Clear search")).Clicked() {
				actions.searchMeetings("")
			}
		})
		return
	}
	emptyState(c, icons.Dialog, i18n.T("No meetings yet"), i18n.T("Start one before your next call. You get a live transcript of both sides, then the summary."), func() {
		if state.Active {
			return
		}
		if primaryButton(c.Key("mt-start"), i18n.T("Start meeting")).Clicked() {
			actions.startMeeting()
		}
		if ghostButton(c.Key("mt-import-empty"), i18n.T("Import recording…")).Clicked() {
			actions.meetingImport()
		}
	})
}

// meetingRow is a meeting: its title, then when and how long, or while searching the line that matched.
func meetingRow(c *ui.Context, row *meetingRowViewState, query string, at int, actions meetingsActions) ui.Element {
	t := c.Theme()
	k := tok(t)
	meta := row.ClockText
	if row.StoppedText != "" {
		meta = row.StoppedText
	} else if row.DurationText != "" {
		meta = i18n.T("%s, %s", meta, row.DurationText)
	}
	if row.SpeakersText != "" {
		meta = i18n.T("%s, %s", meta, row.SpeakersText)
	}
	return listRow(c, "mt-row-"+row.ID, false, func() { actions.openMeetingDetail(row.ID) }, func() {
		ui.Icon(c, meetingModeIcon(row.ModeCode).Linear).Size(px(t, 16), px(t, 16)).TextColor(k.Ink(.55)).Shrink(0)
		rowText(c).Grow(1).Children(func() {
			markedText(c, row.Title, query, curIn(at, 0)).FontWeight(500).SingleLine().Ellipsis("…").MinWidth(0)
			ui.Row(c).Gap(px(t, 6)).MinWidth(0).Children(func() {
				caption(c, meta).TextColor(k.Ink(.55)).SingleLine().Shrink(0)
				if query != "" && row.Snippet != "" {
					markedText(c, row.Snippet, query, curIn(at, len(findFolded(row.Title, query)))).FontSize(px(t, fsCaption)).TextColor(k.Text2).SingleLine().Ellipsis("…").MinWidth(0)
				}
			})
		})
		switch {
		case row.Recording:
			tintChip(c, row.StatusLabel, k.Danger)
		case row.StatusLabel != "":
			tagChip(c, row.StatusLabel).TextColor(k.Warning).Background(k.Ink(.08))
		}
	}, nil)
}

func meetingsPager(c *ui.Context, state *meetingsViewState, actions meetingsActions, local *meetingsLocalUI) {
	t := c.Theme()
	ui.Row(c).Gap(px(t, sp2)).AlignItems(ui.Center).Justify(ui.End).Shrink(0).Children(func() {
		if ghostButton(c.Key("mt-page-prev"), i18n.T("Previous page")).Disabled(local.page == 0).Clicked() {
			actions.showMeetingsPage(local.page - 1)
		}
		caption(c, i18n.T("Page %d", local.page+1))
		if ghostButton(c.Key("mt-page-next"), i18n.T("Next page")).Disabled(!state.HasMore).Clicked() {
			actions.showMeetingsPage(local.page + 1)
		}
	})
}

func meetingDeleteDialog(c *ui.Context, local *meetingsLocalUI, actions meetingsActions) {
	open := local.delID != ""
	if !open {
		return
	}
	dialogFrame(c, "mt-del-dlg", &open, i18n.T("Delete this meeting?"), "", 420, func() {
		ui.Text(c, i18n.T("Its transcript, summary and audio are deleted. This cannot be undone."))
	}, func() {
		ui.Spacer(c)
		if ui.Button(c.Key("mt-del-cancel"), i18n.T("Cancel")).AutoFocus().Clicked() {
			open = false
		}
		if recordButton(c.Key("mt-del-ok"), i18n.T("Delete meeting")).Clicked() {
			open = false
			actions.deleteMeeting(local.delID)
		}
	})
	if !open {
		local.delID = ""
	}
}

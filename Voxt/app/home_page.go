package main

// Home (/home): what is still to set up, the models in use, the last
// results, one thing to try next, and the last 30 days.

import (
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

func homePage(c *ui.Context, state *homeViewState, actions homeActions) {
	c.After(time.Minute) // the rolling usage windows change at local midnight
	topBar(c, i18n.T("Home"), "", func() {
		dropButton(c.Key("home-sidebar"), icons.SidebarMinimalistic, i18n.T("Customize sidebar")).Menu(func(menu *ui.Menu) {
			homeSidebarMenu(menu, state.Sidebar, actions)
		})
	})
	pageScroll(c, "home-scroll").Grow(1).MinHeight(0).Children(func() {
		pageColumn(c).Gap(px(c.Theme(), 20)).Children(func() {
			if state.Error != "" {
				notice(c, "home-history-error", noticeError, i18n.T("Could not read the history."), state.Error, nil, nil)
			}
			homeReadiness(c, state, actions)
			homeSteps(c, state, actions)
			homeModels(c, state, actions)
			homeRecent(c, state, actions)
			homeNext(c, state, actions)
			homeMonth(c, state, actions)
		})
	})
}

func homeSidebarMenu(menu *ui.Menu, state homeSidebarState, actions homeActions) {
	item := func(path, label string) {
		id := path[1:]
		if slices.Contains(state.Disabled, id) {
			if menu.Item(i18n.T("Enable %s", label)).Chosen() {
				actions.setHomeLink(path, true, true)
			}
			return
		}
		hidden := slices.Contains(state.Hidden, id)
		if menu.Item(label).Checked(!hidden).Chosen() {
			actions.setHomeLink(path, hidden, false)
		}
	}
	item("/notes", i18n.T("Notes"))
	menu.Separator()
	item("/transcribe", i18n.T("Transcribe"))
	item("/translate", i18n.T("Translate"))
	item("/rewrite", i18n.T("Rewrite"))
	item("/meetings", i18n.T("Meetings"))
	item(tasksPath, i18n.T("Tasks"))
	if state.SGLiveOn {
		item(sglivePath, "SGLive")
	} else if state.SGLiveAvailable && menu.Item(i18n.T("SGLive settings")).Chosen() {
		actions.navigate(sgliveSetupPath)
	}
	menu.Separator()
	item("/dictionary", i18n.T("Dictionary"))
	item("/snippets", i18n.T("Snippets"))
}

// homeSection is a card under its title, with trailing at the title's right.
func homeSection(c *ui.Context, key, title string, trailing, body func()) {
	ui.Column(c.Key(key)).Shrink(0).Children(func() {
		groupTitle(c, title, trailing)
		body()
	})
}

// homeStepMark is the circle before a step: its number, or ✓ once done (number 0).
func homeStepMark(c *ui.Context, number int) {
	t := c.Theme()
	k := tok(t)
	mark := ui.Row(c).Size(px(t, 18), px(t, 18)).Center().Radius(px(t, 9)).Shrink(0)
	if number == 0 {
		mark.Background(k.Accent).Children(func() {
			ui.Icon(c, icons.Check.Linear).Size(px(t, 12), px(t, 12)).TextColor(k.OnAccent)
		})
		return
	}
	mark.Border(1.5, k.Ink(.3)).Children(func() {
		ui.Text(c, strconv.Itoa(number)).FontSize(px(t, fsMicro)).TextColor(k.Text2).SingleLine()
	})
}

// homeSteps are a new user's first five things to try.
func homeSteps(c *ui.Context, state *homeViewState, actions homeActions) {
	if len(state.Steps) == 0 {
		return
	}
	t := c.Theme()
	k := tok(t)
	homeSection(c, "home-steps", i18n.T("Get the most out of Voxt"), func() {
		caption(c, state.StepsDone).SingleLine()
	}, func() {
		rows(c, func() {
			for index, step := range state.Steps {
				inGroup(c, ui.Row(c.Key(step.ID)).Gap(px(t, 10)).AlignItems(ui.Center)).Children(func() {
					number := index + 1
					if step.Done {
						number = 0
					}
					homeStepMark(c, number)
					text := settingText(c, step.Title, "", step.Text).Grow(1).MinWidth(0)
					if step.Done {
						text.TextColor(k.Text3)
						return
					}
					if ui.Button(c.Key("go"), step.Action).Label(step.Title + ": " + step.Action).Shrink(0).Clicked() {
						actions.startHomeStep(step.ID)
					}
				})
			}
		})
	})
}

// rows is a group's card without its title.
func rows(c *ui.Context, fn func()) {
	saved := groupRows
	groupRows = 0
	groupCard(c).Children(fn)
	groupRows = saved
}

func homeModels(c *ui.Context, state *homeViewState, actions homeActions) {
	t := c.Theme()
	k := tok(t)
	homeSection(c, "home-models", i18n.T("Models"), func() {
		if ghostButton(c.Key("manage"), i18n.T("Manage")).Clicked() {
			actions.navigate("/settings/models")
		}
	}, func() {
		groupCard(c).Row().Wrap().Padding(px(t, sp1)).Children(func() {
			for _, model := range state.Models {
				ic, path := icons.LineMicrophone, "/settings/models"
				if model.ID == "home-llm" {
					ic, path = icons.LineSparkles, "/settings/language-models"
				}
				col := k.Success
				switch model.Status {
				case "warning":
					col = k.Warning
				case "danger":
					col = k.Danger
				}
				cell := ui.Row(c.Key(model.ID)).Grow(1).Basis(px(t, 250)).MinWidth(0).Padding(px(t, 10), px(t, sp3)).Gap(px(t, sp3)).AlignItems(ui.Center).Radius(px(t, 7))
				if cell.Hovered() {
					cell.Background(k.Hover)
				}
				cell.Children(func() {
					open := ui.ButtonBase(c.Key("open")).Grow(1).MinWidth(0).Gap(px(t, sp3)).Justify(ui.Start).AlignItems(ui.Center).Label(model.Role + ": " + model.Name)
					open.Children(func() {
						ui.Box(c).Size(px(t, 30), px(t, 30)).Radius(px(t, 8)).Background(k.AccentSoft).Center().Shrink(0).Children(func() {
							ui.Icon(c, ic.Linear).Size(px(t, 16), px(t, 16)).TextColor(k.AccentInk)
						})
						ui.Column(c).Grow(1).MinWidth(0).LineHeight(1.35).Children(func() {
							caption(c, model.Role).SingleLine().Ellipsis("…").MinWidth(0)
							truncText(c, model.Name).FontWeight(500)
							ui.Row(c).Gap(px(t, 6)).AlignItems(ui.Center).MinWidth(0).Children(func() {
								statusDot(c, col)
								truncText(c, model.State).FontSize(px(t, fsCaption)).TextColor(col)
							})
						})
					})
					if open.Clicked() {
						actions.navigate(path)
					}
					if model.Action != "" && ui.Button(c.Key("fix"), model.Action).Label(model.Role+": "+model.Action).Shrink(0).Clicked() {
						actions.fixHomeReadiness(model.Fix)
					}
				})
			}
		})
	})
}

func homeRecent(c *ui.Context, state *homeViewState, actions homeActions) {
	if state.Loading {
		return
	}
	t := c.Theme()
	k := tok(t)
	homeSection(c, "home-recent", i18n.T("Recent"), func() {
		if len(state.Recent) > 0 && ghostButton(c.Key("history"), i18n.T("All history")).Clicked() {
			actions.navigate("/history")
		}
	}, func() {
		groupCard(c).Padding(px(t, sp1)).Children(func() {
			if len(state.Recent) == 0 {
				homeNothingYet(c, state, actions)
				return
			}
			for _, item := range state.Recent {
				open := item.Kind == "meetings" || item.Kind == "notes"
				label := i18n.T("Copy")
				if open {
					label = i18n.T("Open")
				}
				act := func() {
					switch item.Kind {
					case "meetings":
						actions.openMeetingDetail(item.ID)
					case "notes":
						actions.navigate("/notes")
					default:
						actions.copyHistoryText(item.Text)
					}
				}
				listRow(c, item.Kind+item.ID, false, nil, func() {
					rowText(c).Grow(1).Children(func() {
						ui.Text(c, strings.ReplaceAll(item.Text, "\n", " ")).FontWeight(500).SingleLine().Ellipsis("…").MinWidth(0)
						ui.Text(c, item.Meta).FontSize(px(t, fsCaption)).TextColor(k.Ink(.55)).SingleLine().Ellipsis("…").MinWidth(0)
					})
				}, func() {
					if ui.Button(c.Key("act"), label).Label(label + ": " + item.Meta).Clicked() {
						act()
					}
				})
			}
		})
	})
}

// homeNothingYet is Recent before the first result: how to get one, or that the history is off.
func homeNothingYet(c *ui.Context, state *homeViewState, actions homeActions) {
	t := c.Theme()
	k := tok(t)
	ui.Row(c).Wrap().GapX(px(t, 6)).GapY(px(t, sp1)).AlignItems(ui.Center).Justify(ui.Center).Padding(px(t, sp5), px(t, sp4)).Children(func() {
		text := func(s string) {
			if s = strings.TrimSpace(s); s != "" {
				ui.Text(c, s).TextColor(k.Text2)
			}
		}
		switch hint := state.Slogan; {
		case !state.KeepHistory:
			text(i18n.T("History is off, so nothing shows here"))
			if ghostButton(c.Key("history-on"), i18n.T("Open settings")).Clicked() {
				actions.navigate("/settings/storage")
			}
		case hint.Keys == "":
			text(i18n.T("Speak anywhere and Voxt types at your cursor"))
			if ghostButton(c.Key("add-shortcut"), hint.Before).Clicked() {
				actions.addHomeShortcut()
			}
		default:
			text(i18n.T("Speak anywhere and Voxt types at your cursor"))
			text(hint.Before)
			keycap(c, hint.Keys)
			text(hint.After)
		}
	})
}

// listRow is a row of a list in a card: what body builds, then its buttons, which show under the pointer or with the keyboard's focus. pick, nil for none, is a click on the row.
func listRow(c *ui.Context, key string, selected bool, pick func(), body, buttons func()) ui.Element {
	t := c.Theme()
	k := tok(t)
	row := ui.Row(c.Key(key)).Gap(px(t, 10)).AlignItems(ui.Center).Padding(px(t, rowPadY), px(t, sp3)).Radius(px(t, 7)).MinHeight(px(t, rowH)).Shrink(0).LineHeight(textLine)
	switch {
	case selected:
		row.Background(k.AccentSoft)
	case row.Hovered():
		row.Background(k.RowHover)
	}
	row.Children(func() {
		if pick != nil {
			b := ui.ButtonBase(c.Key("pick")).Grow(1).MinWidth(0).Gap(px(t, 10)).AlignItems(ui.Center).Justify(ui.Start).Checked(selected)
			b.Children(body)
			if b.Clicked() {
				pick()
			}
		} else {
			body()
		}
		if buttons != nil {
			side := ui.Row(c.Key("side")).Gap(px(t, sp1)).AlignItems(ui.Center).Shrink(0).LineHeight(controlLine)
			side.Children(buttons)
			if !row.Hovered() && !side.FocusWithin() {
				side.Opacity(0)
			}
		}
	})
	return row
}

// homeNext is one feature the user has not tried, until they do or hide it.
func homeNext(c *ui.Context, state *homeViewState, actions homeActions) {
	next := state.Next
	if next == nil {
		return
	}
	t := c.Theme()
	k := tok(t)
	groupCard(c.Key("home-next")).Row().Padding(px(t, 14), px(t, sp4)).Gap(px(t, 14)).AlignItems(ui.Center).Shrink(0).Children(func() {
		ui.Box(c).Size(px(t, 36), px(t, 36)).Radius(px(t, 9)).Background(k.AccentSoft).Center().Shrink(0).Children(func() {
			ui.Icon(c, navIcon("/"+next.ID).Linear).Size(px(t, 16), px(t, 16)).TextColor(k.AccentInk)
		})
		ui.Column(c).Grow(1).MinWidth(0).Gap(px(t, 2)).Children(func() {
			ui.Text(c, next.Title).FontWeight(500)
			caption(c, next.Text)
		})
		if ui.Button(c.Key("open"), next.Action).Shrink(0).Clicked() {
			actions.startHomeStep(next.ID)
		}
		if iconButtonSized(c.Key("hide"), icons.Close, i18n.T("Not now"), 28, 14).Clicked() {
			actions.hideHomeNext(next.ID)
		}
	})
}

// homeMonth is the last 30 days in three numbers, and the days Voxt was used.
func homeMonth(c *ui.Context, state *homeViewState, actions homeActions) {
	if state.Activity == nil || !state.KeepHistory || !state.Activity.Any {
		return
	}
	t := c.Theme()
	homeSection(c, "home-month", i18n.T("Last 30 days"), func() {
		if ghostButton(c.Key("share"), i18n.T("Share")).Clicked() {
			actions.openInsightsShare()
		}
	}, func() {
		groupCard(c).Row().Wrap().GapX(px(t, 26)).GapY(px(t, 14)).Padding(px(t, 14), px(t, sp4)).AlignItems(ui.Center).Children(func() {
			for i, stat := range state.Activity.Stats {
				ui.Column(c.Key(i)).Gap(px(t, 2)).Shrink(0).Label(stat.Value + " " + stat.Label).Children(func() {
					ui.Text(c, stat.Value).FontSize(px(t, fsTitle)).FontWeight(600).FontFeatures("tnum").SingleLine()
					caption(c, stat.Label).SingleLine()
				})
			}
			ui.Spacer(c)
			homeActivityGrid(c, state.Activity)
		})
	})
}

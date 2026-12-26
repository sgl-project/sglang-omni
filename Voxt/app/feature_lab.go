package main

// Lab: how each feature hears, polishes and delivers, and the settings of each step.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

type labNavigation interface {
	navigate(string)
	// openPersonalDictionary opens the Dictionary page on the personal one.
	openPersonalDictionary()
}

type labActions interface {
	labNavigation
	revertLabChange(id string)
	// saveLabText saves what the sheet edits; restoreLabText goes back to Voxt's.
	setDictionaryASRHints(on bool)
	// runLabTest sends the test's text through feature's instructions.
	runLabTest(feature string)
}

// labLocalUI is what Lab has open, and what is chosen on its pages.
type labLocalUI struct {
	changes bool
	sheet   labSheetUI
	full    bool   // the instructions' full text shows
	flash   string // the layer to light up, come to from Settings
	// step is each feature's chosen step, kept for the way back.
	step map[string]int
	// sums shows the meetings' summary's instructions, not the correction's.
	sums int
}

// labColumnW is the width of a feature's page in Lab.
const labColumnW = 820

func labBody(c *ui.Context, title, sub string, width float32, trailing, body func()) {
	t := c.Theme()
	topBar(c, title, sub, trailing)
	pageScroll(c, "lab-scroll").Grow(1).MinHeight(0).Children(func() {
		ui.Column(c).FillWidth().MaxWidth(px(t, width+2*pagePadX)).AlignSelf(ui.Center).Padding(px(t, 22), px(t, pagePadX), px(t, 40)).Gap(px(t, groupGap)).Children(body)
	})
}

func labOverview(c *ui.Context, state *labViewState, actions labActions, local *labLocalUI) {
	t := c.Theme()
	k := tok(t)
	lab := labColor(t)
	labBody(c, i18n.T("How it works"), i18n.T("Each feature: one model hears, one model polishes"), labColumnW, nil, func() {
		labPicture(c, state)
		settingGroup(c, i18n.T("Features"), func() {
			for _, feature := range state.Features {
				var mark *ui.Color
				if feature.Changed {
					mark = &lab
				}
				navRowMark(c, "lab-"+feature.Feature, feature.Title, feature.Note, "", mark, func() { actions.navigate("/lab-" + feature.Feature) })
			}
		})
		ui.Column(c).Gap(px(t, sp2)).Shrink(0).Children(func() {
			settingGroup(c, i18n.T("Every feature also reads"), func() {
				navRow(c, "lab-words", i18n.T("Dictionary"), i18n.T("Hints for hearing, spellings for polishing"), state.Words, func() { actions.navigate("/dictionary") })
				navRow(c, "lab-notes", i18n.T("Personal dictionary"), i18n.T("Added after Voxt’s rules, everywhere"), state.Notes, actions.openPersonalDictionary)
				about := i18n.T("Context for hearing you, not a prompt for the language model. Correcting a meeting reads it too")
				if state.AboutUnused {
					about = i18n.T("The speech models in use don’t take it, but correcting a meeting does")
				}
				navRow(c, "lab-about", i18n.T("About the speech"), about, state.About, func() { local.sheet.edit(labAbout) })
				if !state.HideApps {
					navRow(c, "lab-rules", i18n.T("App rules"), i18n.T("Write differently in the apps you choose"), state.Rules, func() { actions.navigate("/app-enhancement") })
				}
			})
			groupNote(c, i18n.T("Change them once, and every feature uses them."))
		})
		settingGroup(c, "", func() {
			if len(state.Changes) == 0 {
				groupBlock(c, func() { ui.Text(c, i18n.T("Everything is on Voxt’s defaults")).TextColor(k.Text2) })
				return
			}
			navRowMark(c, "lab-changes", state.Title, i18n.T("See each one, and put it back if you like"), "", &lab, func() { local.changes = true })
		})
	})
	labChangesDialog(c, state, actions, local)
}

// labPicture is the way every feature works: what it takes, the two models, and what comes out.
func labPicture(c *ui.Context, state *labViewState) {
	t := c.Theme()
	k := tok(t)
	groupCard(c.Key("lab-picture")).Padding(px(t, 16), px(t, 18)).Gap(px(t, sp3)).Shrink(0).Children(func() {
		ui.Text(c, i18n.T("Every feature works the same way")).FontWeight(600)
		ui.Row(c).Gap(px(t, sp2)).AlignItems(ui.Stretch).Children(func() {
			for i, block := range []struct {
				step   string
				models []labModelUse
				what   string
			}{
				{i18n.X("Lab step", "Start"), []labModelUse{{Name: i18n.T("You speak")}}, i18n.T("In any app")},
				{i18n.T("Hear"), state.Hears, i18n.T("Sound to words")},
				{i18n.X("Lab step", "Polish"), state.Polishes, i18n.T("Tidies, translates or writes")},
				{i18n.T("Result"), []labModelUse{{Name: i18n.T("Typed where you are")}}, i18n.T("Or shown in a card")},
			} {
				if i > 0 {
					ui.Text(c, "→").TextColor(k.Ink(.30)).AlignSelf(ui.Center).Shrink(0)
				}
				ui.Column(c.Key(i)).Grow(1).Basis(0).MinWidth(0).Padding(px(t, 9), px(t, 11)).Gap(px(t, 2)).Radius(px(t, 9)).Background(k.Ink(.045)).Children(func() {
					small := func(text string, ink float32) {
						ui.Text(c, text).FontSize(px(t, fsCaption)).LineHeight(1.35).TextColor(k.Ink(ink))
					}
					small(block.step, .4)
					for _, model := range block.models {
						truncText(c, model.Name).FontWeight(600).TextColor(k.Ink(.9))
						if model.Features != "" {
							small(model.Features, .6)
						}
					}
					small(block.what, .6)
				})
			}
		})
	})
}

func labChangesDialog(c *ui.Context, state *labViewState, actions labActions, local *labLocalUI) {
	if len(state.Changes) == 0 {
		local.changes = false
	}
	t := c.Theme()
	modal(c.Key("lab-changes-dialog"), &local.changes, func() {
		ui.Column(c).Width(px(t, 460)).Gap(px(t, sp3)).Children(func() {
			ui.Text(c, state.Title).FontSize(px(t, fsSection)).FontWeight(600)
			ui.Scroll(c.Key("list")).MaxHeight(px(t, 380)).Children(func() {
				rows(c, func() {
					for _, change := range state.Changes {
						inGroup(c, ui.Row(c.Key(change.ID)).Gap(px(t, sp2)).AlignItems(ui.Center)).Children(func() {
							ui.Column(c).Grow(1).MinWidth(0).Gap(px(t, 2)).Children(func() {
								ui.Text(c, change.Text).FontWeight(500)
								caption(c, change.Where)
							})
							if change.Feature != "" && ghostButton(c.Key("open"), i18n.T("Open")).Label(i18n.T("Open")+": "+change.Text).Clicked() {
								local.changes = false
								actions.navigate(change.Path)
							}
							if ui.Button(c.Key("revert"), i18n.T("Put back")).Label(i18n.T("Put back") + ": " + change.Text).Clicked() {
								actions.revertLabChange(change.ID)
							}
						})
					}
				})
			})
			if ui.Button(c.Key("done"), i18n.T("Done")).AlignSelf(ui.End).Clicked() {
				local.changes = false
			}
		})
	})
}

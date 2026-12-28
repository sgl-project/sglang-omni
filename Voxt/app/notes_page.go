package main

// The Notes page (/notes): stored notes and the note shortcut controls.

import (
	"slices"
	"strings"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

type notesLocalUI struct {
	listUI ui.ListState
	query  string
	find   finder
	// editID is the note edited in place, as draft; saving: its save runs.
	editID string
	draft  string
	saving bool
}

func notesPage(c *ui.Context, state *notesViewState, actions notesActions, local *notesLocalUI) {
	t := c.Theme()
	query := strings.TrimSpace(local.query)
	shown := state.Rows
	if query != "" {
		shown = slices.DeleteFunc(slices.Clone(shown), func(note notesRowViewState) bool {
			return len(findFolded(note.Text, query)) == 0 && len(findFolded(note.AppName, query)) == 0
		})
	}
	topBar(c, i18n.T("Notes"), state.Shortcut.PageHint, func() {
		if len(state.Rows) == 0 && query == "" {
			return
		}
		if query != "" {
			local.find.count(c, query, len(shown))
		}
		topSearch(c, "notes-search", &local.query, i18n.T("Search notes"))
		if iconButton(c.Key("notes-settings"), icons.Tuning2, i18n.T("Note settings")).Shrink(0).Clicked() {
			actions.navigate("/settings/shortcuts")
		}
	})
	ui.Column(c).FillWidth().MaxWidth(px(t, pageMaxW)).AlignSelf(ui.Center).Grow(1).MinHeight(0).
		Padding(px(t, 22), px(t, pagePadX), px(t, sp6)).Gap(px(t, 14)).Children(func() {
		featureShortcutRows(c, state.Shortcuts, actions)
		if state.Error != "" {
			notice(c, "notes-err", noticeError, i18n.T("Could not read the notes."), state.Error, func() {
				if ghostButton(c.Key("notes-retry"), i18n.T("Try again")).Clicked() {
					actions.loadNotes()
				}
			}, nil)
		}
		if len(state.Rows) > 0 {
			keyNotice(c, state.KeyNotice, actions)
			keyProblem(c, state, actions)
		}
		switch {
		case !state.Read:
		case len(state.Rows) == 0:
			notesEmpty(c, state, actions)
		case len(shown) == 0:
			emptyState(c, icons.Magnifer, i18n.T("No note matches “%s”", query), "", func() {
				if ghostButton(c.Key("notes-clear"), i18n.T("Clear search")).Clicked() {
					local.query = ""
				}
			})
		default:
			row := func(note notesRowViewState) { noteRow(c, note, query, state.ReadingFont, actions, local) }
			if len(shown) > 40 { // more than a window: lay out only what shows
				groupCard(c).Grow(1).MinHeight(0).Children(func() {
					ui.List(c.Key("notes-list"), &local.listUI, len(shown)).Grow(1).MinHeight(0).Padding(px(t, sp1)).
						ItemKey(func(index int) any { return shown[index].ID }).Rows(func(r ui.ListRow) { row(shown[r.Index]) })
				})
				return
			}
			groupCard(c).Shrink(1).MinHeight(0).Children(func() {
				pageScroll(c, "notes-scroll").Shrink(1).MinHeight(0).Children(func() {
					ui.Column(c).Padding(px(t, sp1)).Children(func() {
						for _, note := range shown {
							row(note)
						}
					})
				})
			})
		}
	})
}

// noteRow is a note: its text, which a click edits in place, the app and time it came from, and Copy and Delete under the pointer.
func noteRow(c *ui.Context, note notesRowViewState, query, font string, actions notesActions, local *notesLocalUI) {
	t := c.Theme()
	if local.editID == note.ID {
		ui.Column(c.Key("note-"+note.ID)).Padding(px(t, 7), px(t, 10)).Gap(px(t, 6)).Children(func() {
			readingFont(ui.TextArea(c.Key("edit-text"), &local.draft).Label(note.EditText).Lines(2, 12).AutoFocus().Disabled(local.saving), font)
			ui.Row(c).Gap(px(t, sp2)).AlignItems(ui.Center).Children(func() {
				caption(c, note.Meta).SingleLine()
				ui.Spacer(c)
				if ui.Button(c.Key("cancel"), i18n.T("Cancel")).Disabled(local.saving).Clicked() {
					local.editID, local.draft = "", ""
				}
				if primaryButton(c.Key("save"), i18n.T("Save")).Disabled(local.saving || strings.TrimSpace(local.draft) == "").Clicked() {
					actions.saveNoteEdit(note.ID, local.draft)
				}
			})
		})
		return
	}
	listRow(c, "note-"+note.ID, false, func() {
		if local.editID == "" {
			local.editID, local.draft = note.ID, note.Text
		}
	}, func() {
		rowText(c).Grow(1).Children(func() {
			readingFont(markedText(c, note.Text, query, -1), font)
			caption(c, note.Meta).SingleLine().Ellipsis("…").MinWidth(0)
		})
	}, func() {
		if ui.Button(c.Key("copy"), i18n.T("Copy")).Label(note.CopyText).Clicked() {
			actions.copyNote(note.Text)
		}
		if ui.Button(c.Key("delete"), i18n.T("Delete")).Label(note.DeleteText).Clicked() {
			actions.deleteDictionaryNote(note.ID, note.Text)
		}
	})
}

// notesEmpty is the page without notes: how to make one, and while the
// shortcut is missing or unusable, the button to choose it.
func notesEmpty(c *ui.Context, state *notesViewState, actions notesActions) {
	t := c.Theme()
	k := tok(t)
	ui.Column(c.Key("notes-empty")).Grow(1).Center().Padding(px(t, sp6)).Children(func() {
		ui.Icon(c, icons.Notes.Linear).Size(px(t, 32), px(t, 32)).TextColor(k.Ink(.3)).Margin(0, 0, px(t, sp3), 0)
		ui.Text(c, i18n.T("No notes yet")).FontWeight(600).TextAlign(ui.Center)
		ui.Text(c, state.Shortcut.EmptyHint).FontSize(px(t, 13)).TextColor(k.Ink(.5)).TextAlign(ui.Center).MaxWidth(px(t, 360)).Margin(px(t, 6), 0, 0, 0)
		if state.EmptyKey == nil {
			return
		}
		keyButton(c, *state.EmptyKey, actions).Height(px(t, 24)).MinWidth(px(t, 120)).Margin(px(t, 12), 0, 0, 0)
		for _, problem := range state.Shortcut.Problems {
			ui.Text(c, problem).FontSize(px(t, 12)).TextColor(k.Warning).TextAlign(ui.Center).Margin(px(t, 6), 0, 0, 0)
		}
	})
}

// keyProblem says over the notes, in a line, why their shortcut does not work.
func keyProblem(c *ui.Context, state *notesViewState, actions notesActions) {
	if len(state.Shortcut.Problems) == 0 {
		return
	}
	t := c.Theme()
	k := tok(t)
	ui.Row(c.Key("notes-key-problem")).Gap(px(t, sp2)).AlignItems(ui.Center).Shrink(0).Padding(px(t, 7), px(t, 8), px(t, 7), px(t, 10)).
		Radius(px(t, 8)).Background(k.Ink(.05)).Children(func() {
		ui.Icon(c, icons.DangerTriangle.Linear).Size(px(t, 14), px(t, 14)).TextColor(k.Warning).Shrink(0)
		ui.Text(c, state.Shortcut.Problems[0]).FontSize(px(t, 12)).Grow(1).MinWidth(0).SingleLine().Ellipsis("…")
		if ghostButton(c.Key("change"), i18n.T("Change…")).FontSize(px(t, 12)).Shrink(0).Clicked() {
			actions.navigate("/settings/shortcuts")
		}
	})
}

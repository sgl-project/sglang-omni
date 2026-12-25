package main

// The Snippets page: each snippet's trigger and text, found by a search
// and sorted, a dialog to add or change one, one to import a JSON file
// (snippets_import.go), and on an empty page a few triggers to start from.

import (
	"strings"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

type snippetsActions interface {
	saveSnippet(id, trigger, text string) string
	deleteSnippet(id string)
	importSnippets()
	importSnippetsFile(path string)
	loadSnippets()
}

// snippetsLocalUI is the page's search and sort, and its dialogs: the
// edit dialog open, the snippet it edits (id "" for a new one), its fields
// as they were opened (was) and the problem a save gave; the import dialog
// open, its file format shown, and the problem its last file had (set by
// importSnippetsFile, which also shows the format).
type snippetsLocalUI struct {
	query         string
	order         snippetOrder
	editOpen      bool
	edit          snippetEdit
	was           snippetEdit
	err           string
	importOpen    bool
	importExample bool
	importErr     string
	// notice is what an import did, shown in the middle of the page for
	// noticeFor from noticeAt (set by the view as it first shows it).
	notice    string
	noticeAt  time.Time
	noticeFor time.Duration
}

type snippetEdit struct{ id, trigger, text string }

func (l *snippetsLocalUI) open(e snippetEdit) {
	l.editOpen, l.edit, l.was, l.err = true, e, e, ""
}

func snippetsPage(c *ui.Context, state *snippetsViewState, actions snippetsActions, local *snippetsLocalUI) {
	t := c.Theme()
	topBar(c, i18n.T("Snippets"), i18n.T("Say a trigger, and Voxt types the text you saved"), func() {
		if state.Total == 0 {
			return // the empty page has them
		}
		topSearch(c, "snippet-search", &local.query, i18n.T("Search snippets"))
		iconButton(c.Key("snippet-sort"), icons.SortVertical, i18n.T("Sort")).Shrink(0).Menu(func(m *ui.Menu) {
			for _, o := range []struct {
				order snippetOrder
				label string
			}{
				{snippetsNewest, i18n.T("Newest first")},
				{snippetsOldest, i18n.T("Oldest first")},
				{snippetsByTrigger, i18n.T("By trigger (A–Z)")},
			} {
				if m.Item(o.label).Checked(local.order == o.order).Chosen() {
					local.order = o.order
				}
			}
		})
		if iconButton(c.Key("snippet-add"), icons.Add, i18n.T("Add a snippet")).Shrink(0).Clicked() {
			local.open(snippetEdit{})
		}
		moreMenu(c.Key("snippet-more"), "", func(m *ui.Menu) {
			if m.Item(i18n.T("Import from a file…")).Chosen() {
				local.importOpen, local.importErr = true, ""
			}
		}).Shrink(0)
	})
	ui.Column(c.Key("snippets-body")).Grow(1).MinHeight(0).Children(func() {
		ui.Column(c).FillWidth().MaxWidth(px(t, pageMaxW)).AlignSelf(ui.Center).Grow(1).MinHeight(0).
			Padding(px(t, 22), px(t, pagePadX), px(t, sp6)).Gap(px(t, 14)).Children(func() {
			if state.Error != "" {
				notice(c, "snippets-err", noticeError, state.Error, "", func() {
					if !state.Ready && ghostButton(c.Key("snippets-retry"), i18n.T("Try again")).Clicked() {
						actions.loadSnippets()
					}
				}, nil)
			}
			switch {
			case !state.Ready:
			case state.Total == 0:
				snippetsEmpty(c, state.Examples, actions, local)
			case len(state.Rows) == 0:
				emptyState(c, icons.LineSearch, i18n.T("No snippet matches “%s”", strings.TrimSpace(local.query)), "", func() {
					if ghostButton(c.Key("snippet-clear-search"), i18n.T("Clear search")).Clicked() {
						local.query = ""
					}
				})
			default:
				groupCard(c.Key("snippets")).Shrink(1).MinHeight(0).Children(func() {
					pageScroll(c, "snippets-scroll").Shrink(1).MinHeight(0).Children(func() {
						ui.Column(c).Padding(px(t, sp1)).Children(func() {
							for _, row := range state.Rows {
								snippetRow(c, row, actions, local)
							}
						})
					})
				})
			}
		})
		snippetsImportNotice(c, local, 0)
	})
	snippetDialog(c, actions, local)
	snippetsImportDialog(c, actions, local)
}

// snippetRow is the trigger in a column of its own, then the text; a click edits it.
func snippetRow(c *ui.Context, row snippetRowViewState, actions snippetsActions, local *snippetsLocalUI) {
	t := c.Theme()
	listRow(c, "snippet-"+row.ID, false, func() {
		local.open(snippetEdit{id: row.ID, trigger: row.Trigger, text: row.Text})
	}, func() {
		ui.Text(c, i18n.T("“%s”", row.Trigger)).FontWeight(500).Tooltip(row.Trigger).SingleLine().Ellipsis("…").Width(px(t, 170)).Shrink(0)
		ui.Text(c, row.Preview).SingleLine().Ellipsis("…").MinWidth(0).Grow(1)
	}, func() {
		if ui.Button(c.Key("delete"), i18n.T("Delete")).Label(i18n.T("Delete %s", row.Trigger)).Clicked() {
			actions.deleteSnippet(row.ID)
		}
	})
}

// snippetsEmpty is the page before the first snippet: examples, each added by a click, and the ways to add one.
func snippetsEmpty(c *ui.Context, examples []snippetExampleViewState, actions snippetsActions, local *snippetsLocalUI) {
	t := c.Theme()
	k := tok(t)
	emptyState(c, icons.LineSnippets, i18n.T("No snippets yet"), i18n.T("Say a trigger, and Voxt types the text you saved"), func() {
		ui.Column(c).FillWidth().Children(func() {
			rows(c, func() {
				for index, ex := range examples {
					row := inGroup(c, ui.ButtonBase(c.Key(index)).Gap(px(t, sp3)).AlignItems(ui.Center).Justify(ui.Start).Label(i18n.T("%s: %s", i18n.T("Add “%s”", ex.Trigger), ex.Text)))
					if row.Hovered() {
						row.Background(k.RowHover)
					}
					row.Children(func() {
						ui.Text(c, i18n.T("“%s”", ex.Trigger)).FontWeight(500).SingleLine().Width(px(t, 150)).Shrink(0)
						fadeLine(c, ex.Text)
					})
					if row.Clicked() {
						if err := actions.saveSnippet("", ex.Trigger, ex.Text); err != "" {
							local.open(snippetEdit{trigger: ex.Trigger, text: ex.Text})
							local.err = err
						}
					}
				}
			})
		})
		if primaryButton(c.Key("snippet-add"), i18n.T("Add a snippet")).Clicked() {
			local.open(snippetEdit{})
		}
		if linkButton(c.Key("snippet-import"), i18n.T("Import from a file")).Clicked() {
			local.importOpen, local.importErr = true, ""
		}
	})
}

// fadeLine is a secondary line of text that fades out where it does not fit.
func fadeLine(c *ui.Context, text string) {
	t := c.Theme()
	face := tok(t).Subtle.Over(tok(t).Bg)
	ui.Row(c).Grow(1).Basis(0).MinWidth(0).Clip().Children(func() {
		caption(c, text).SingleLine().Shrink(0)
		ui.Box(c).Absolute().Top(0).Bottom(0).Right(0).Width(px(t, sp6)).Gradient(face.Alpha(0), face, 90).PassThrough()
	})
}

// snippetDialog adds or changes a snippet.
func snippetDialog(c *ui.Context, actions snippetsActions, local *snippetsLocalUI) {
	t := c.Theme()
	if !local.editOpen {
		return
	}
	edit := &local.edit
	title := i18n.T("Add snippet")
	if edit.id != "" {
		title = i18n.T("Edit snippet")
	}
	submit := func() {
		if local.err = actions.saveSnippet(edit.id, edit.trigger, edit.text); local.err == "" {
			local.editOpen = false
		}
	}
	if dialogFrame(c, "snippet-dlg", &local.editOpen, title, "", 480, func() {
		fieldInfo(c, i18n.T("Trigger"), i18n.T("Words you won’t say by accident, like “organize thoughts prompt”: Voxt replaces them wherever they come up."), func() {
			input := ui.TextInput(c.Key("snippet-trigger"), &edit.trigger).Label(i18n.T("Trigger to say")).Placeholder(i18n.T("my work email")).AutoFocus()
			if input.Changed() {
				local.err = ""
			}
		})
		fieldInfo(c, i18n.T("Snippet"), i18n.T("What Voxt types, as written here."), func() {
			area := ui.TextArea(c.Key("snippet-text"), &edit.text).Label(i18n.T("Text of the snippet")).MinHeight(px(t, 120))
			if area.Changed() {
				local.err = ""
			}
		})
		if local.err != "" {
			warnLine(c, local.err)
		}
	}, func() {
		if edit.id != "" && ghostButton(c.Key("snippet-delete"), i18n.T("Delete")).Clicked() {
			local.editOpen = false
			actions.deleteSnippet(edit.id)
		}
		ui.Spacer(c)
		if ui.Button(c.Key("snippet-cancel"), i18n.T("Cancel")).Clicked() {
			local.editOpen = false
		}
		if primaryButton(c.Key("snippet-save"), i18n.T("Save")).Clicked() {
			submit()
		}
	}).Dismissed() && local.edit != local.was {
		local.editOpen = true
	}
}

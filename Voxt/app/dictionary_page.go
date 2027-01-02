package main

// The Dictionary page (/dictionary): one column, as Snippets. The header
// holds the active profile (with more than one), the settings, the more
// menu and Add term; under it a line says what the page is for, then the
// two views (terms, the personal dictionary) and their search, the
// suggestions waiting for a click, and the terms in a card. The switches
// that decide where terms go live in the settings dialog and the more menu.
// Controllers own storage, settings, files and models.

import (
	"strings"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

type dictionaryLocalUI struct {
	query          string
	find           finder
	listUI         ui.ListState
	settingsOpen   bool
	editOpen       bool
	edit           termEdit
	editWas        termEdit
	allSuggestions bool
	tab            int
	notes          speechContextState
	notesQuery     string
	notesFind      finder
	scanOpen       bool
	profileEdit    dictionaryProfileEdit
	// profileDeleteOpen asks whether to delete profileDeleteID.
	profileDeleteOpen bool
	profileDeleteID   string
}

type termEdit struct {
	id            string
	term, aliases string
	note          string
	enabled       bool
	err           string
	saving        bool
	createdAt     time.Time
	original      string
	suggestion    string
	profile       string // the profile the term was opened in: a switch must not retarget Save/Delete
}

// dictRowH is a word row's height, dictWordW the column its word has, and
// dictFindW the width of either view's search.
const (
	dictRowH  = 36
	dictWordW = 150
	dictFindW = 260
)

func dictionaryPage(c *ui.Context, state *dictionaryViewState, actions dictionaryActions, local *dictionaryLocalUI) {
	t := c.Theme()
	hits := findHits(state.ListFor, len(state.Terms), func(index int) []string { return termTexts(state.Terms[index]) })
	matches := findFolded(local.notes.text, local.notesQuery)
	empty := len(state.Terms) == 0 && strings.TrimSpace(state.ListFor) == "" && local.query == ""
	dictionaryHeader(c, state, actions, local, empty)
	ui.Column(c).FillWidth().MaxWidth(px(t, pageMaxW)).AlignSelf(ui.Center).Grow(1).MinHeight(0).
		Padding(px(t, 22), px(t, pagePadX), px(t, sp6)).Gap(px(t, groupGap)).Children(func() {
		// Here and not in the bar, so that an empty dictionary has it too.
		ui.Column(c).Gap(px(t, sp2)).Shrink(0).Children(func() {
			ui.Row(c).Gap(px(t, sp3)).AlignItems(ui.Center).Children(func() {
				segmentedSome(c.Key("dict-tab"), &local.tab, []string{i18n.T("Words"), i18n.T("Personal dictionary")}, nil, nil).Label(i18n.T("Dictionary view"))
				ui.Spacer(c)
				if local.tab == dictNotesTab {
					local.notesFind.count(c, local.notesQuery, len(matches))
					local.notesFind.field(c, "dict-notes-find", &local.notesQuery, i18n.T("Find in the personal dictionary"), px(t, dictFindW)).Label(i18n.T("Search personal dictionary"))
				} else if !empty {
					local.find.count(c, state.ListFor, hits[len(state.Terms)])
					if local.find.field(c, "dict-search", &local.query, i18n.T("Search words"), px(t, dictFindW)).Label(i18n.T("Search dictionary")).Changed() {
						actions.searchDictionary(local.query)
					}
				}
			})
			groupNote(c, i18n.T("Words come from your fixes or are added one by one, and help Voxt hear them too. The personal dictionary is what you write yourself, for the LLM only. You can use both at once."))
		})
		if local.tab == dictNotesTab {
			dictionaryNotesView(c, &state.Notes, actions, local, matches)
		} else {
			dictionaryTermsView(c, state, actions, local, hits)
		}
	})
	termDialog(c, state, actions, local)
	scanDialog(c, &state.Scan, actions, local)
	dictSettingsDialog(c, state, actions, local)
	dictionaryProfileDialogs(c, state, actions, local)
}

// dictionaryHeader is the page's bar: the list in use when there are several, everything rarer in the menu, and Add a word.
func dictionaryHeader(c *ui.Context, state *dictionaryViewState, actions dictionaryActions, local *dictionaryLocalUI, empty bool) {
	sub := i18n.T("Voxt learns your names and terms from your fixes, so they’re typed right")
	if local.tab == dictNotesTab {
		sub = i18n.T("Rules for the language model in Markdown, such as when a spelling applies.")
	}
	topBar(c, i18n.T("Dictionary"), sub, func() {
		if local.tab == dictNotesTab {
			return
		}
		if empty && len(state.Profiles) > 1 {
			dictionaryProfilePicker(c, state, actions, local) // the other lists may have words
		}
		if empty {
			return
		}
		if len(state.Profiles) > 1 {
			dictionaryProfilePicker(c, state, actions, local)
		}
		if iconButton(c.Key("dict-add"), icons.Add, i18n.T("Add a word")).Shrink(0).Clicked() {
			actions.openDictionaryTerm("")
		}
		moreMenu(c.Key("dict-more"), "", func(menu *ui.Menu) {
			if menu.Item(i18n.T("Import…")).Chosen() {
				actions.importTerms()
			}
			if state.LegacyImport && menu.Item(i18n.T("Import from Voxt 1.x…")).Chosen() {
				actions.importLegacy()
			}
			if len(state.Profiles) <= 1 && menu.Item(i18n.T("Separate lists for work and personal…")).Chosen() {
				actions.openDictionaryProfileEdit("")
			}
			if menu.Item(i18n.T("Export as CSV…")).Chosen() {
				actions.exportTerms("csv")
			}
			if menu.Item(i18n.T("Export as text…")).Chosen() {
				actions.exportTerms("txt")
			}
			if state.CanScan {
				if menu.Item(i18n.T("Find words in your history…")).Chosen() {
					actions.openDictionaryScan()
				}
			} else if menu.Item(i18n.T("Find words in your history (needs an LLM service)…")).Chosen() {
				actions.openDictionaryModels()
			}
			menu.Separator()
			if menu.Item(i18n.T("Dictionary settings…")).Chosen() {
				local.settingsOpen = true
			}
		}).Shrink(0)
	})
}

func dictionaryTermsView(c *ui.Context, state *dictionaryViewState, actions dictionaryActions, local *dictionaryLocalUI, hits []int) {
	t := c.Theme()
	if local.find.advance(hits[len(state.Terms)]) {
		row, _ := rowOf(hits, local.find.cur)
		local.listUI.ScrollIntoView(row)
	}
	if !state.Enabled {
		notice(c, "dict-off", noticeInfo, i18n.T("The dictionary is off, so its terms are not used."), "", func() {
			if ghostButton(c.Key("dict-turn-on"), i18n.T("Turn on")).Label(i18n.T("Turn on the dictionary")).Clicked() {
				actions.setDictionaryEnabled(true)
			}
		}, nil)
	}
	if state.Error != "" {
		notice(c, "dict-err", noticeError, i18n.T("Could not read the dictionary."), state.Error, func() {
			if ghostButton(c.Key("dict-retry"), i18n.T("Try again")).Clicked() {
				actions.loadDict()
			}
		}, nil)
	}
	if strings.TrimSpace(state.ListFor) == "" {
		suggestionsSection(c, state, actions, local)
	}
	switch {
	case !state.Read:
	case len(state.Terms) == 0:
		dictEmpty(c, state, actions, local)
	default:
		current, currentAt := rowOf(hits, local.find.cur)
		inset := px(t, sp1)
		ui.Column(c.Key("dict-words-card")).Shrink(1).MinHeight(px(t, 120)).Children(func() {
			listTitle(c, i18n.T("All your words")).Tooltip(state.CountLabel)
			// The card is as tall as its rows and shrinks with the window;
			// then the list scrolls inside it.
			groupCard(c.Key("dict-card")).Shrink(1).MinHeight(0).Children(func() {
				dictColumns(c)
				ui.List(c.Key("dict-list"), &local.listUI, len(state.Terms)).Height(float32(len(state.Terms))*px(t, dictRowH)+2*inset).
					Shrink(1).MinHeight(0).Padding(0, inset, inset).
					ItemKey(func(index int) any { return state.Terms[index].ID }).Rows(func(row ui.ListRow) {
					at := -1
					if row.Index == current {
						at = currentAt
					}
					termRow(c, state.Terms[row.Index], state.ListFor, at, actions)
				})
			})
		})
	}
	if _, height := c.Size(); height < px(t, 560) && len(state.Suggestions) > 0 {
		return // no room for it: Dictionary settings has it too
	}
	if state.Read && len(state.Terms) == 0 && len(state.Suggestions) == 0 && strings.TrimSpace(state.ListFor) == "" {
		return // the empty page has one thing to look at
	}
	rows(c, func() {
		formRow(c, "dict-learn-row", i18n.T("Learn from my fixes"), i18n.T("Fix a word right after Voxt types it, and it’s remembered"), func() {
			on := state.Learn
			if toggle(c.Key("dict-learn"), &on).Label(i18n.T("Learn from my fixes")).Disabled(!state.Enabled).Changed() {
				actions.setDictionaryLearn(on)
			}
		})
	})
}

// heardChip is something speech recognition writes instead of a word.
func heardChip(c *ui.Context, spans []ui.Span, text string) {
	t := c.Theme()
	k := tok(t)
	ui.RichText(c, spans...).Label(text).Tooltip(text).FontSize(px(t, 12)).TextColor(k.Text70).SingleLine().Ellipsis("…").MinWidth(0).
		Padding(px(t, 1), px(t, 7)).Radius(px(t, 5)).Background(k.Fill).LineHeight(1.35)
}

// dictColumns names the two columns of a card of words.
func dictColumns(c *ui.Context) {
	t := c.Theme()
	ui.Row(c).Gap(px(t, 10)).Padding(px(t, sp2), px(t, 14), px(t, 2)).Shrink(0).Children(func() {
		caption(c, i18n.T("Word")).Width(px(t, dictWordW)).Shrink(0).SingleLine()
		caption(c, i18n.T("Sounds like")).SingleLine()
	})
}

func dictEmpty(c *ui.Context, state *dictionaryViewState, actions dictionaryActions, local *dictionaryLocalUI) {
	if query := strings.TrimSpace(state.ListFor); query != "" {
		emptyState(c, icons.Magnifer, i18n.T("No word matches “%s”", query), "", func() {
			if ghostButton(c.Key("dict-clear-search"), i18n.T("Clear search")).Clicked() {
				actions.searchDictionary("")
			}
		})
		return
	}
	sub := i18n.T("Fix a word right after Voxt types it, or add the names and terms you use")
	if state.Notes.InUse {
		sub = i18n.T("Your personal dictionary is in use. Words you add here are used with it")
	}
	emptyState(c, icons.NotebookBookmark, i18n.T("No words yet"), sub, func() {
		if primaryButton(c.Key("dict-empty-add"), i18n.T("Add a word")).Clicked() {
			actions.openDictionaryTerm("")
		}
		ui.Row(c).Wrap().Gap(px(c.Theme(), sp2)).Justify(ui.Center).Children(func() {
			if linkButton(c.Key("dict-empty-import"), i18n.T("Import from a file")).Clicked() {
				actions.importTerms()
			}
			if state.LegacyImport && linkButton(c.Key("dict-empty-legacy"), i18n.T("Import from Voxt 1.x")).Clicked() {
				actions.importLegacy()
			}
			if state.CanScan && linkButton(c.Key("dict-empty-scan"), i18n.T("Find words in your history")).Clicked() {
				actions.openDictionaryScan()
			}
			if linkButton(c.Key("dict-empty-settings"), i18n.T("Dictionary settings")).Clicked() {
				local.settingsOpen = true
			}
		})
	})
}

func termTexts(term dictionaryTermViewState) []string {
	return []string{term.Term, term.AliasesText, term.Note}
}

// termRow is a word and what speech recognition may write instead, then its note; a click edits it.
func termRow(c *ui.Context, term dictionaryTermViewState, query string, at int, actions dictionaryActions) {
	t := c.Theme()
	k := tok(t)
	texts := termTexts(term)
	termMatches, aliasMatches := len(findFolded(texts[0], query)), len(findFolded(texts[1], query))
	listRow(c, "term-"+term.ID, false, func() { actions.openDictionaryTerm(term.ID) }, func() {
		word := markedText(c, term.Term, query, curIn(at, 0)).Tooltip(term.Term).FontWeight(500).SingleLine().Ellipsis("…").Width(px(t, dictWordW)).Shrink(0)
		if !term.Enabled {
			word.TextColor(k.Text3)
		}
		ui.Row(c).Grow(1).MinWidth(0).Gap(px(t, 6)).AlignItems(ui.Center).Children(func() {
			if term.AliasesText != "" {
				before := termMatches
				for _, alias := range strings.Split(term.AliasesText, i18n.T(", ")) {
					heardChip(c, markSpans(k.Danger, ui.Span{}, alias, query, curIn(at, before)), alias)
					before += len(findFolded(alias, query))
				}
			}
			if term.Note != "" {
				ui.RichText(c, markSpans(k.Danger, ui.Span{}, term.Note, query, curIn(at, termMatches+aliasMatches))...).Label(term.Note).Tooltip(term.Note).
					FontSize(px(t, fsCaption)).TextColor(k.Text3).SingleLine().Ellipsis("…").MinWidth(0)
			}
		})
		if !term.Enabled {
			tagChip(c, i18n.T("Off")).Tooltip(i18n.T("Click to turn on"))
		}
	}, func() {
		if ui.Button(c.Key("delete"), i18n.T("Delete")).Label(i18n.T("Delete %s", term.Term)).Clicked() {
			actions.deleteDictionaryTerm(term.ID, term.Term, "")
		}
	}).Height(px(t, dictRowH))
}

func termDialog(c *ui.Context, state *dictionaryViewState, actions dictionaryActions, local *dictionaryLocalUI) {
	t := c.Theme()
	if !local.editOpen {
		return
	}
	edit := &local.edit
	title := i18n.T("Add a word")
	subtitle := ""
	if edit.id != "" {
		title = i18n.T("Edit word")
	} else if edit.suggestion != "" {
		for _, suggestion := range state.Suggestions {
			if suggestion.Key == edit.suggestion && suggestion.HeardText != "" {
				subtitle = i18n.T("Voxt heard “%s”", suggestion.HeardText)
				break
			}
		}
	}
	if dialogFrame(c, "term-dlg", &local.editOpen, title, subtitle, 460, func() {
		fieldInfo(c, i18n.T("Word"), i18n.T("As it should be written: Voxt, Kubernetes, 豆包."), func() {
			input := ui.TextInput(c.Key("term-term"), &edit.term).Label(i18n.T("Term as written")).Placeholder("Voxt").AutoFocus()
			if input.Changed() {
				edit.err = ""
			}
			if input.Submitted() {
				actions.submitTerm()
			}
		})
		fieldInfo(c, i18n.T("Sounds like"), i18n.T("Wrong spellings to replace, separated by commas: Vox T, 沃克斯特."), func() {
			ui.TextInput(c.Key("term-aliases"), &edit.aliases).Label(i18n.T("Aliases of the term")).Placeholder(i18n.T("Vox T, 沃克斯特"))
		})
		fieldInfo(c, i18n.T("Note"), i18n.T("Only for you, never sent."), func() {
			ui.TextArea(c.Key("term-note"), &edit.note).Label(i18n.T("Note on the term")).MinHeight(px(t, 56))
		})
		checkbox(c.Key("term-enabled"), &edit.enabled, i18n.T("Use this word"))
		if edit.err != "" {
			warnLine(c, edit.err)
		}
	}, func() {
		if edit.id != "" && ghostButton(c.Key("term-delete"), i18n.T("Delete")).Clicked() {
			local.editOpen = false
			actions.deleteDictionaryTerm(edit.id, edit.original, edit.profile)
		}
		ui.Spacer(c)
		if ui.Button(c.Key("term-cancel"), i18n.T("Cancel")).Clicked() {
			local.editOpen = false
		}
		if primaryButton(c.Key("term-save"), i18n.T("Save")).Disabled(edit.saving).Clicked() {
			actions.submitTerm()
		}
	}).Dismissed() && local.edit != local.editWas {
		local.editOpen = true
	}
}

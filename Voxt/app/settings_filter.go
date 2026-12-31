package main

import (
	"slices"
	"strconv"
	"strings"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// settingsSearchQuery is set while a settings section builds; settingRow
// hides rows that do not match (FB3). settingsSearchHits counts the ones
// that do, so the section can say when none does.
var (
	settingsSearchQuery string
	settingsSearchHits  int
)

// settingsFind is Find in settings while a section builds (#3869): the
// matches of query in the names shown are marked (settingsName), n counts
// them as they build, cur is the current one (from 1, 0 for none), and
// reveal brings it into view in this frame.
var settingsFind struct {
	query  string
	n, cur int
	reveal bool
	field  string // the first matching field of the row being built
}

// settingsSearchResult is a row shown as a global result. text is the
// one description or value with the match when the title itself has none.
type settingsSearchResult struct {
	title, text string
	first       int // first visible match in the destination, zero for a search-only hit
}

// settingsSearchIndexing builds another section invisibly for global results:
// its controls stay hidden while the matching rows are collected.
var (
	settingsSearchIndexing     bool
	settingsSearchIndexResults []settingsSearchResult
)

// settingsName is a row's, heading's or value's text, with Find's matches marked.
func settingsName(c *ui.Context, name string) ui.Element {
	f := &settingsFind
	// A compact result and its expanded row must contribute the same
	// matches. Both use the first matching field, in display order.
	if f.field == "" || name != f.field {
		return ui.Text(c, name)
	}
	m := len(findFolded(name, f.query))
	if m == 0 {
		return ui.Text(c, name)
	}
	f.field = ""
	if settingsSearchIndexing {
		if n := len(settingsSearchIndexResults); n > 0 {
			result := &settingsSearchIndexResults[n-1]
			if result.first == 0 && (name == result.title || name == result.text) {
				result.first = f.n + 1
			}
		}
		f.n += m
		return ui.Text(c, name)
	}
	cur := -1
	if f.cur > f.n && f.cur <= f.n+m {
		cur = f.cur - f.n - 1
	}
	f.n += m
	el := markedText(c, name, f.query, cur)
	if cur >= 0 && f.reveal {
		el.ScrollIntoView()
	}
	return el
}

// settingsSearchShows reports whether a row or heading showing these texts
// matches settingsSearchQuery, counting it in settingsSearchHits.
func settingsSearchShows(parts ...string) bool { return settingsSearchShowsWith(nil, parts...) }

// settingsSearchShowsWith is settingsSearchShows for a row also found by texts
// it does not show, such as its tip. A global result never shows those.
func settingsSearchShowsWith(hidden []string, parts ...string) bool {
	settingsFind.field = ""
	if !settingsTextMatches(settingsSearchQuery, slices.Concat(parts, hidden)...) {
		return false
	}
	query := settingsFind.query
	if settingsSearchIndexing {
		query = settingsSearchQuery
	}
	if query == "" || len(parts) == 0 {
		return true
	}
	result := settingsSearchResult{title: parts[0]}
	for i, part := range parts {
		if len(findFolded(part, query)) != 0 {
			settingsFind.field = part
			if i != 0 {
				result.text = part
			}
			break
		}
	}
	if settingsSearchQuery != "" {
		if settingsSearchIndexing {
			settingsSearchIndexResults = append(settingsSearchIndexResults, result)
		} else {
			settingsSearchHits++
		}
	}
	return true
}

// settingsGlobalSearchResults lists matches from every section except the one
// already showing. Choosing one keeps the query, so the destination shows and
// locates the same row through the section's own search.
func settingsGlobalSearchResults(c *ui.Context, state settingsDialogViewState, actions settingsDialogActions, local settingsDialogLocalUI) {
	query := strings.TrimSpace(local.Form.search)
	// Typing changes the form after this frame's model; the next frame has
	// every other section's state.
	if query == "" || state.SearchSectionStates == nil {
		return
	}
	current := strings.TrimPrefix(state.Path, "/")
	findQuery := settingsFind.query
	for _, section := range state.Sections {
		if section.ID == current {
			continue
		}
		savedQuery := settingsSearchQuery
		settingsSearchQuery = query
		savedCount := settingsFind.n
		settingsFind.query, settingsFind.n = query, 0
		settingsSearchIndexing = true
		settingsSearchIndexResults = nil
		ui.Column(c.Key("settings-search-index-" + section.ID)).Invisible().Height(0).Children(func() {
			settingsSectionContent(c, section.ID, state, actions, local)
		})
		results := settingsSearchIndexResults
		settingsSearchIndexResults = nil
		settingsSearchQuery = savedQuery
		settingsSearchIndexing = false
		settingsFind.n = savedCount
		if len(results) != 0 {
			id := section.ID
			// A section label in the results list disappears on navigation.
			settingsFind.query = ""
			settingGroup(c, section.Title, func() {
				settingsFind.query = query
				for i, result := range results {
					navRowMark(c, "settings-search-result-"+id+"-"+strconv.Itoa(i), result.title, result.text, "", nil, func() {
						local.Form.find, local.Form.findJump = finder{}, result.first
						actions.navigate("/settings/" + id)
					})
				}
			})
		}
	}
	settingsFind.query = findQuery
}

// settingsCaption is a row's description in the settings search.
func settingsCaption(c *ui.Context, text string) ui.Element {
	return settingsName(c, text).FontSize(px(c.Theme(), fsCaption)).TextColor(tok(c.Theme()).Text2).LineHeight(1.4)
}

// settingsTextMatches reports whether every word of query is in parts, or
// in their English source text (a Chinese label is found by its English
// name too).
func settingsTextMatches(query string, parts ...string) bool {
	query = strings.ToLower(strings.TrimSpace(query))
	if query == "" {
		return true
	}
	var b strings.Builder
	for _, p := range parts {
		if strings.TrimSpace(p) == "" {
			continue
		}
		if b.Len() > 0 {
			b.WriteByte(' ')
		}
		b.WriteString(p)
		if en := i18n.Source(p); en != "" {
			b.WriteByte(' ')
			b.WriteString(en)
		}
	}
	hay := strings.ToLower(b.String())
	for _, term := range strings.Fields(query) {
		if !strings.Contains(hay, term) {
			return false
		}
	}
	return true
}

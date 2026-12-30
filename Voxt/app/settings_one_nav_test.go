package main

import (
	"fmt"
	"image/color"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestNavIconSettingsRoot: /settings is a page, not an unknown settings
// section; its sections and the other top-level pages keep their own icons.
func TestNavIconSettingsRoot(t *testing.T) {
	if got := navIcon(settingsPath); got != icons.Settings {
		t.Errorf("navIcon(%q) = %v, want icons.Settings", settingsPath, got)
	}
	for _, section := range buildSettingsSections(i18n.NewTranslator("en")) {
		path := settingsPath + "/" + section.id
		if got, want := navIcon(path), settingsSectionIcon(section.id); got != want {
			t.Errorf("navIcon(%q) changed its section icon", path)
		}
	}
	for _, group := range navGroups {
		for _, page := range group.pages {
			if page.path == settingsPath {
				continue
			}
			if got := navIcon(page.path); got != page.icon {
				t.Errorf("navIcon(%q) no longer returns its page icon", page.path)
			}
		}
	}
}

// shownText is a text or a control's label, and the part of it in view.
type shownText struct {
	text string
	box  ui.Rect
}

// shownTexts are the texts in view, left to right as built. The Tester gives
// only the first of a name, and "Models" is a row, a title and a heading.
func shownTexts(tt *ui.Tester) []shownText {
	var shown []shownText
	labels := reflect.ValueOf(tt).Elem().FieldByName("rt").Elem().FieldByName("labels")
	for i := range labels.Len() {
		r := labels.Index(i).FieldByName("r")
		at := func(name string) float32 { return float32(r.FieldByName(name).Float()) }
		if box := (ui.Rect{X: at("X"), Y: at("Y"), W: at("W"), H: at("H")}); box.W > 0 && box.H > 0 {
			shown = append(shown, shownText{labels.Index(i).FieldByName("text").String(), box})
		}
	}
	return shown
}

// settingsColumns reads what a window shows as the main sidebar, the menu of
// Settings and the content of the section chosen.
type settingsColumns struct {
	t       *testing.T
	a       *app
	tt      *ui.Tester
	sidebar []shownText         // before Settings opened
	menu    map[string]string   // the title of each section in the menu
	content map[string][]string // what each section showed
}

// split is the frame's texts, cut at the main sidebar's edge.
func (s *settingsColumns) split() (edge float32, sidebar, page []shownText) {
	edge = railWidth
	if !s.a.shellLocal().nav.rail {
		edge = s.a.shellLocal().nav.sideW
	}
	for _, shown := range shownTexts(s.tt) {
		if shown.box.X+shown.box.W <= edge {
			sidebar = append(sidebar, shown)
		} else if shown.text != "Divider" {
			page = append(page, shown)
		}
	}
	return edge, sidebar, page
}

func (s *settingsColumns) clickSidebar(path string) {
	s.t.Helper()
	_, sidebar, _ := s.split()
	i := slices.IndexFunc(sidebar, func(shown shownText) bool { return shown.text == pageTitle(path) })
	if i < 0 {
		s.t.Fatalf("the main sidebar has no %q: %v", pageTitle(path), sidebar)
	}
	s.click(sidebar[i].box)
}

func (s *settingsColumns) click(box ui.Rect) {
	s.tt.ClickAt(box.X+box.W/2, box.Y+box.H/2)
	frames(s.tt)
}

// rows are the menu's rows in view: the texts of the column the menu starts
// with, under the top bar.
func (s *settingsColumns) rows() map[string]ui.Rect {
	edge, _, page := s.split()
	rows := map[string]ui.Rect{}
	for id, title := range s.menu {
		for _, shown := range page {
			if shown.text == title && shown.box.Y >= titleBarHeight && shown.box.X < edge+48 {
				rows[id] = shown.box // the last is the text in the row
			}
		}
	}
	return rows
}

func (s *settingsColumns) clickSection(id string) {
	s.t.Helper()
	edge, _, _ := s.split()
	for _, dy := range []float32{0, -2000, 200, 200, 200, 200, 200} {
		s.tt.Scroll(edge+40, 200, 0, dy)
		frames(s.tt)
		if row, ok := s.rows()[id]; ok && row.H > 10 {
			s.click(row)
			return
		}
	}
	s.t.Fatalf("no row %q in the menu beside %q", s.menu[id], s.tt.Texts())
}

// check fails unless the three columns show, with section id chosen.
func (s *settingsColumns) check(id string) {
	s.t.Helper()
	edge, sidebar, page := s.split()
	if !slices.Equal(sidebar, s.sidebar) {
		s.t.Errorf("the main sidebar changed:\n got %v\nwant %v", sidebar, s.sidebar)
	}
	if got := s.a.shownPath(); got != settingsPath+"/"+id {
		s.t.Errorf("at %s, want %s/%s", got, settingsPath, id)
	}
	back, _, _ := strings.Cut(i18n.T("Back to %s"), "%s")
	for _, label := range s.tt.AccessLabels() {
		if label == i18n.T("Close") || label == i18n.T("Back") || strings.HasPrefix(label, back) {
			s.t.Errorf("a button %q", label)
		}
	}

	rows := s.rows()
	if _, ok := rows[id]; !ok || len(rows) < 5 {
		s.t.Fatalf("the menu is not beside the main sidebar, or %q is out of view: %v", s.menu[id], rows)
	}
	img, menuEnd := s.tt.Image(), float32(0)
	face := func(row ui.Rect) color.Color { return img.At(int(row.X)-3, int(row.Y+row.H/2)) }
	for other, row := range rows {
		if row.X <= edge {
			s.t.Errorf("the menu's %q at %v is under the main sidebar, %v wide", s.menu[other], row, edge)
		}
		if other != id && face(row) == face(rows[id]) {
			s.t.Errorf("%q does not stand out from %q in the menu", s.menu[id], s.menu[other])
		}
		menuEnd = max(menuEnd, row.X+row.W)
	}

	var content []string
	for _, shown := range page {
		if shown.box.Y < titleBarHeight || shown.text == s.menu[id] || shown.box.X < rows[id].X+rows[id].W && shown.box.X < edge+48 {
			continue
		}
		if shown.box.X <= menuEnd {
			s.t.Errorf("%q at %v is over the menu, which ends at %v", shown.text, shown.box, menuEnd)
		}
		content = append(content, shown.text)
	}
	if len(content) == 0 {
		s.t.Fatalf("no content beside the menu: %v", page)
	}
	if !slices.ContainsFunc(page, func(shown shownText) bool { return shown.box.Y < titleBarHeight && shown.text == s.menu[id] }) {
		s.t.Errorf("the page is not titled %q", s.menu[id])
	}
	for other, texts := range s.content {
		if other != id && slices.Equal(texts, content) {
			s.t.Errorf("%q shows the content of %q: %q", s.menu[id], s.menu[other], content)
		}
	}
	s.content[id] = content
}

// TestSettingsKeepsThreeColumns: Settings is the main sidebar as it was, the
// menu of sections, and the content of the one chosen, all in view at once,
// for every section, the first time and after leaving.
func TestSettingsKeepsThreeColumns(t *testing.T) {
	for _, size := range [][2]int{{windowWidth, windowHeight}, {windowMinWidth, windowMinHeight}} {
		for _, language := range []string{"en", "zh-Hans"} {
			t.Run(fmt.Sprintf("%dx%d/%s", size[0], size[1], language), func(t *testing.T) {
				shipSGLive(t)
				a, _, tt := newTestApp(t)
				readyModels(a) // no notice, which has a close button
				a.updateSettings(func(s *settings.Settings) {
					s.General.Language = language
					s.Features.TasksOn, s.Features.SGLive.On = true, true
				})
				a.applyLocale()
				tt.SetSize(size[0], size[1])
				a.navigate("/home")
				frames(tt)
				s := &settingsColumns{t: t, a: a, tt: tt, menu: map[string]string{}, content: map[string][]string{}}
				_, s.sidebar, _ = s.split()
				var ids []string
				for _, group := range settingsGroups() {
					for _, section := range settingsSections(a.prefs.Features) {
						if slices.Contains(group.ids, section.id) {
							ids, s.menu[section.id] = append(ids, section.id), section.title
						}
					}
				}
				last := "general"
				for _, id := range ids {
					t.Run(id, func(t *testing.T) {
						s.t = t
						for range 2 { // again after leaving, which once showed nothing
							s.clickSidebar(settingsPath)
							s.check(last)
							s.clickSection(id)
							s.check(id)
							last = id
							s.clickSidebar("/home")
							if a.settingsOpen || a.shownPath() != "/home" {
								t.Fatalf("Home in the main sidebar went to %s", a.shownPath())
							}
						}
					})
				}
			})
		}
	}
}

// TestSettingsModelCardsFitBesideTheColumns: the services' cards take two
// columns in the default window and one in the smallest, beside a full sidebar.
func TestSettingsModelCardsFitBesideTheColumns(t *testing.T) {
	for _, size := range []struct{ w, columns int }{{windowWidth, 2}, {windowMinWidth, 1}} {
		a, _, tt := newTestApp(t)
		a.updateSettings(func(s *settings.Settings) { s.Appearance.RailChosen = true })
		tt.SetSize(size.w, 3000)
		a.navigate(modelsPath)
		frames(tt)
		first, ok1 := tt.Find("Anthropic")
		second, ok2 := tt.Find("Google Gemini")
		third, ok3 := tt.Find("OpenAI")
		if !ok1 || !ok2 || !ok3 {
			t.Fatal("the services' cards are not on the page")
		}
		if two := first.X != second.X || second.X != third.X; two != (size.columns == 2) {
			t.Errorf("at %d the cards are at %v, %v and %v, want %d columns", size.w, first.X, second.X, third.X, size.columns)
		}
	}
}

// TestSettingsContentStaysByTheColumn: in a large window a section starts
// beside the column, and a feature's own page stays centered.
func TestSettingsContentStaysByTheColumn(t *testing.T) {
	a, _, tt := newTestApp(t)
	left := func(width int, path, text string) float32 {
		t.Helper()
		tt.SetSize(width, windowHeight)
		a.navigate(path)
		frames(tt)
		r, ok := tt.Find(text)
		if !ok {
			t.Fatalf("no %q at %s", text, path)
		}
		return r.X
	}
	if small, large := left(windowWidth, "/settings/general", "Open Voxt at login"), left(2200, "/settings/general", "Open Voxt at login"); small != large {
		t.Errorf("the section starts at %v in a large window, want %v", large, small)
	}
	if small, large := left(windowWidth, "/transcribe", "LLM polish"), left(2200, "/transcribe", "LLM polish"); large < small+400 {
		t.Errorf("Transcribe starts at %v in a large window and %v in the default one, want it centered", large, small)
	}
}

// TestSettingsNavKeepsTheSectionInView: in a small window the column scrolls
// to a section opened from elsewhere.
func TestSettingsNavKeepsTheSectionInView(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowMinWidth, windowMinHeight)
	a.navigate("/settings/general")
	frames(tt)
	hidden, ok := tt.Find("Permissions")
	if ok && hidden.Y < windowMinHeight {
		t.Fatalf("Permissions is in view at %+v, so this test proves nothing", hidden)
	}
	a.navigate("/settings/permissions")
	frames(tt)
	if err := tt.ClickControl("History and storage"); err != nil || a.shownPath() != "/settings/storage" {
		t.Errorf("the column did not scroll to Permissions: %v, at %s", err, a.shownPath())
	}
}

// TestSettingsNavKeyboard: the arrows go on through the sections, whose
// pages do not take the focus from the column.
func TestSettingsNavKeyboard(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/shortcuts")
	frames(tt)
	clickControl(t, tt, "General")
	for _, step := range []struct {
		key  ui.Key
		want string
	}{{ui.KeyDown, "/settings/shortcuts"}, {ui.KeyDown, "/settings/languages"}, {ui.KeyUp, "/settings/shortcuts"}} {
		tt.Key(0, step.key)
		frames(tt)
		if got := a.shownPath(); got != step.want {
			t.Fatalf("the arrow opened %q, want %s", got, step.want)
		}
	}
}

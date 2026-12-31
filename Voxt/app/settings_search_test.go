package main

import (
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// TestSettingsSearchFindsRows: Find in settings finds a row by its name
// even when the section's name does not match, and in Chinese by the
// English name too (#3788: "Dock" found nothing in General).
func TestSettingsSearchFindsRows(t *testing.T) {
	a, _, tt := newTestApp(t)
	t.Cleanup(func() { i18n.SetLocale("en") })
	a.navigate("/settings/general")
	frames(tt)
	for _, c := range []struct{ locale, query, want string }{
		{"en", dockWord, "Show Voxt in"},
		{"en", "Setup", "Setup guide"},
		{"zh-Hans", zhDockWord, "Voxt 显示在"},
		{"zh-Hans", strings.ToLower(zhDockWord), "Voxt 显示在"},
		{"zh-Hans", i18n.Platform("程序坞", "任务栏"), "Voxt 显示在"},
		{"zh-Hans", i18n.Platform("菜单栏", "托盘"), "Voxt 显示在"},
	} {
		i18n.SetLocale(c.locale)
		a.settingsForm.search = platformText(c.query)
		if !has(tt, c.want) {
			t.Errorf("%s %q: no %q in %q", c.locale, c.query, c.want, tt.Texts())
		}
	}
	a.settingsForm.search = zhDockWord
	if has(tt, "登录时打开") {
		t.Errorf(`zh-Hans "Dock" shows rows that do not match: %q`, tt.Texts())
	}
	// A section with nothing that matches says so, and shows nothing else.
	i18n.SetLocale("en")
	a.navigate("/settings/languages")
	if !has(tt, "Nothing in this section matches your search.") || has(tt, "Voxt’s language") {
		t.Errorf(`languages "Dock": %q`, tt.Texts())
	}
	// The section's name shows it whole.
	a.navigate("/settings/storage")
	a.settingsForm.search = "storage"
	if !has(tt, "Space used") {
		t.Errorf(`storage "storage": %q`, tt.Texts())
	}
}

// TestSettingsSearchFindsGroups: Find in settings finds a group by its title,
// as its count of matches does, and shows the group's rows and no other.
func TestSettingsSearchFindsGroups(t *testing.T) {
	a, _, tt := newTestApp(t)
	t.Cleanup(func() { i18n.SetLocale("en") })
	i18n.SetLocale("zh-Hans")
	a.loadSettingsForm()
	a.navigate("/settings/appearance")
	a.settingsForm.search = "侧边栏"
	frames(tt)
	if !has(tt, "侧边栏显示的功能") || !has(tt, "1 处") {
		t.Fatalf("missing sidebar search result in %q", tt.Texts())
	}
	clickControl(t, tt, "全部显示")
	for _, want := range []string{"笔记", "会议", "转录", "翻译", "改写", "Vocode", "SGLive", "词典", "片段"} {
		if !has(tt, "在侧边栏显示"+want) {
			t.Errorf("no %q in %q", want, tt.Texts())
		}
	}
	if has(tt, "这一部分没有匹配的内容") || has(tt, "减弱动态效果") {
		t.Errorf("shows %q", tt.Texts())
	}
}

// TestSettingsSearchFindsOtherSections: a query that matches only another
// section still finds its row, and choosing the result opens that section.
func TestSettingsSearchFindsOtherSections(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/general")
	frames(tt)
	a.settingsForm.search = "screenshot"
	frames(tt)
	if !has(tt, "Screen recording") {
		t.Fatalf("General search does not find Permissions' screen-recording row: %q", tt.Texts())
	}
	click(t, tt, "Screen recording")
	frames(tt)
	if got := a.shownPath(); got != "/settings/permissions" {
		t.Errorf("result opened %q, want /settings/permissions", got)
	}
	if !has(tt, "Screen recording") {
		t.Errorf("destination does not locate the screen-recording row: %q", tt.Texts())
	}

	i18n.SetLocale("zh-Hans")
	a.navigate("/settings/general")
	a.settingsForm.search = "截图"
	frames(tt)
	if !has(tt, i18n.T("Screen recording")) {
		t.Errorf("General search in Chinese does not find Permissions' screen-recording row: %q", tt.Texts())
	}
}

// dockWord is what the user calls where Voxt shows besides the menu bar:
// the Dock on macOS, the taskbar on Windows.
var dockWord = i18n.Platform("Dock", "Taskbar")

// zhDockWord is dockWord as a Chinese user types it: "Dock" on macOS, whose
// Chinese name is rarely used, and 任务栏 on Windows, where "taskbar" also
// names the General section in its search words.
var zhDockWord = i18n.Platform("Dock", "任务栏")

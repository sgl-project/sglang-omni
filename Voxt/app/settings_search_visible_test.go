package main

import (
	"fmt"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// TestSettingsFindIncludesGlobalResults: How it works' search counts and
// marks matches in the other sections it shows as results, and Return
// walks them without leaving the query's matches behind.
func TestSettingsFindIncludesGlobalResults(t *testing.T) {
	a, _, tt := newTestApp(t)
	i18n.SetLocale("zh-Hans")
	a.navigate("/settings/how-it-works")
	click(t, tt, i18n.T("Find in settings"))
	a.settingsForm.search = "规则"
	frames(tt)
	if !hasExact(tt, "5 处") {
		t.Fatalf("the visible matches are not all counted: %q", tt.Texts())
	}
	for i := 1; i <= 5; i++ {
		tt.Key(0, ui.KeyEnter)
		frames(tt)
		if !hasExact(tt, fmt.Sprintf("第 %d 处，共 5 处", i)) {
			t.Fatalf("match %d is not current: %q", i, tt.Texts())
		}
	}
	rect, ok := tt.Find("Voxt 自带的整理规则")
	if !ok || rect.Y < titleBarHeight || rect.Y+rect.H > windowHeight {
		t.Fatalf("the Transcribe result is not in view: %+v, %v", rect, ok)
	}
	img, red := tt.Image(), tok(ui.LightTheme()).Danger
	marked := false
	for y := max(int(rect.Y), 0); y < min(int(rect.Y+rect.H), img.Bounds().Dy()); y++ {
		for x := max(int(rect.X), 0); x < min(int(rect.X+rect.W), img.Bounds().Dx()); x++ {
			if near(img.RGBAAt(x, y), red) {
				marked = true
			}
		}
	}
	if !marked {
		t.Error("the Transcribe result contains the query but is not marked")
	}
}

// TestSettingsSearchFindsRightSideValues: a value at the right of a row is
// searchable even when the row's title and note do not contain the query.
func TestSettingsSearchFindsRightSideValues(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/storage")
	state := a.storageSettingsModel()
	if state.DataPath == "" {
		t.Fatal("the storage fixture has no data path")
	}
	a.settingsForm.search = state.DataPath
	frames(tt)
	matches := len(findFolded(state.DataPath, state.DataPath)) + len(findFolded(state.ModelPath, state.DataPath))
	if !has(tt, i18n.T("Data folder")) || !hasExact(tt, fmt.Sprintf("%d matches", matches)) {
		t.Errorf("the rows found by their right-side values: %q", tt.Texts())
	}
}

// TestSettingsSearchFindsFeatureNotes: a feature row's description is part
// of the lookup, and every match in it joins the Find count.
func TestSettingsSearchFindsFeatureNotes(t *testing.T) {
	a, _, tt := newTestApp(t)
	i18n.SetLocale("zh-Hans")
	a.navigate("/settings/how-it-works")
	a.settingsForm.search = "需要语音识别模型"
	frames(tt)
	for _, feature := range []string{"转录", "翻译", "改写", "会议"} {
		if !has(tt, feature) {
			t.Errorf("the %s row was not found by its description: %q", feature, tt.Texts())
		}
	}
	if !hasExact(tt, "4 处") {
		t.Errorf("the description matches are not counted: %q", tt.Texts())
	}
}

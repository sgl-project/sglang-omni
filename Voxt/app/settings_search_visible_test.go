package main

import (
	"fmt"
	"image/png"
	"os"
	"path/filepath"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// TestSettingsFindIncludesGlobalResults: How it works' search counts and
// marks results in other sections. The App rules section label is not
// a twelfth destination. Return walks the results without losing the query.
func TestSettingsFindIncludesGlobalResults(t *testing.T) {
	a, _, tt := newTestApp(t)
	i18n.SetLocale("zh-Hans")
	a.navigate("/settings/how-it-works")
	click(t, tt, i18n.T("Find in settings"))
	a.settingsForm.search = "规则"
	frames(tt)
	if !hasExact(tt, "11 处") {
		t.Fatalf("the visible matches are not all counted: %q", tt.Texts())
	}
	for i := 1; i <= 11; i++ {
		tt.Key(0, ui.KeyEnter)
		frames(tt)
		if !hasExact(tt, fmt.Sprintf("第 %d 处，共 11 处", i)) {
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

// TestSettingsSearchModelRowsCollectedOnce: a model name and its family name
// each collect and count the model row once, without hiding family matches.
func TestSettingsSearchModelRowsCollectedOnce(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate(modelsPath)
	for _, test := range []struct {
		query string
		want  string
		count string
	}{
		{"Qwen3-ASR 1.7B (8bit)", "Qwen3-ASR 1.7B (8bit)", "2 matches"},
		{"Qwen3-ASR", "Qwen3-ASR 0.6B (4bit)", "6 matches"},
	} {
		a.settingsForm.search = test.query
		frames(tt)
		if !has(tt, test.want) {
			t.Errorf("%q does not show %q: %q", test.query, test.want, firstTexts(tt))
		}
		if !hasExact(tt, test.count) {
			t.Errorf("%q does not count each row once (%q): %q", test.query, test.count, tt.Texts())
		}
	}
}

// TestSettingsGlobalSearchRestoresFindQuery: closing Settings after a global
// search does not leave Find marking Home's Models heading.
func TestSettingsGlobalSearchRestoresFindQuery(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate(modelsPath)
	a.settingsForm.search = "model"
	frames(tt)
	a.navigate("/home")
	frames(tt)
	title, ok := tt.Find("Models")
	if !ok {
		t.Fatal("Home has no Models heading")
	}
	img, red := tt.Image(), tok(ui.LightTheme()).Danger
	marked := false
	for y := max(int(title.Y), 0); y < min(int(title.Y+title.H), img.Bounds().Dy()); y++ {
		for x := max(int(title.X), 0); x < min(int(title.X+title.W), img.Bounds().Dx()); x++ {
			if near(img.RGBAAt(x, y), red) {
				marked = true
			}
		}
	}
	if marked {
		t.Error("Home's Models heading stayed marked after Settings closed")
	}
}

func visibleTextCount(tt *ui.Tester, text string) int {
	count := 0
	for _, visible := range tt.Texts() {
		if visible == text {
			count++
		}
	}
	return count
}

// TestSettingsSearchResultsMarkDescriptionAndValue: other-section results
// display the description or value that matched, mark and count it, and let
// Return step to it. VOXTNEW_SNAPSHOTS also saves the description result.
func TestSettingsSearchResultsMarkDescriptionAndValue(t *testing.T) {
	t.Run("description", func(t *testing.T) {
		a, _, tt := newTestApp(t)
		i18n.SetLocale("zh-Hans")
		a.navigate("/settings/general")
		click(t, tt, i18n.T("Find in settings"))
		a.settingsForm.search = "需要语音识别模型"
		a.dialogCache.valid = false
		_ = a.settingsDialogModel(a.now())
		frames(tt)
		if !hasExact(tt, "4 处") {
			t.Fatalf("the other sections' description matches are not counted: %q", firstTexts(tt))
		}
		if got := visibleTextCount(tt, "需要语音识别模型"); got == 0 {
			t.Errorf("the description is not shown in a result row: %q", firstTexts(tt))
		}
		if redPixels(tt) == 0 {
			t.Error("the description result is not marked")
		}
		if output := os.Getenv("VOXTNEW_SNAPSHOTS"); output != "" {
			if err := os.MkdirAll(output, 0o755); err != nil {
				t.Fatal(err)
			}
			file, err := os.Create(filepath.Join(output, "settings-search-description-result.png"))
			if err != nil {
				t.Fatal(err)
			}
			encodeErr := png.Encode(file, tt.Image())
			closeErr := file.Close()
			if encodeErr != nil {
				t.Fatal(encodeErr)
			}
			if closeErr != nil {
				t.Fatal(closeErr)
			}
		}
		tt.Key(0, ui.KeyEnter)
		frames(tt)
		if !hasExact(tt, "第 1 处，共 4 处") {
			t.Errorf("Return does not step through the description results: %q", firstTexts(tt))
		}
	})

	t.Run("value", func(t *testing.T) {
		a, _, tt := newTestApp(t)
		a.navigate("/settings/general")
		state := a.storageSettingsModel()
		if state.DataPath == "" {
			t.Fatal("the storage fixture has no data path")
		}
		click(t, tt, i18n.T("Find in settings"))
		a.settingsForm.search = state.DataPath
		a.dialogCache.valid = false
		_ = a.settingsDialogModel(a.now())
		frames(tt)
		if !hasExact(tt, "2 matches") {
			t.Errorf("the other section's value matches are not counted: %q", firstTexts(tt))
		}
		if got := visibleTextCount(tt, state.DataPath); got == 0 {
			t.Errorf("the value is not shown in a result row: %q", firstTexts(tt))
		}
		if redPixels(tt) == 0 {
			t.Error("the value result is not marked")
		}
		tt.Key(0, ui.KeyEnter)
		frames(tt)
		if !hasExact(tt, "1 of 2") {
			t.Errorf("Return does not step through the value result: %q", firstTexts(tt))
		}
	})
}

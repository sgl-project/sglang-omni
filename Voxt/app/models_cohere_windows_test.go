package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
)

func TestWindowsCohereLanguageHint(t *testing.T) {
	prev := i18n.Locale()
	t.Cleanup(func() { i18n.SetLocale(prev) })
	for locale, want := range map[string]string{"en": "Without a language hint, Cohere defaults to English.", "zh-Hans": "未指定语种时，Cohere 默认按英语转录"} {
		t.Run(locale, func(t *testing.T) {
			host, err := loadMeetingDemoHost("testdata/meeting")
			if err != nil {
				t.Fatal(err)
			}
			selectMeetingDemoFixture(t, host, locale+"/models-page-normal")
			var anchor string
			for _, card := range host.modelsViewState().ASR {
				for _, row := range card.Rows {
					if row.ID == models.ASRCohere {
						anchor = row.Name
					}
				}
			}
			if anchor == "" {
				t.Fatal("missing Cohere")
			}
			tt := newMeetingDemoTester(t, host)
			tt.SetSize(1000, 6000)
			frames(tt)
			if tt.HasText(want) {
				t.Fatal("unexpected hint with details collapsed")
			}
			click(t, tt, anchor)
			if !tt.HasText(want) {
				t.Fatalf("missing hint on %q", anchor)
			}
		})
	}
}

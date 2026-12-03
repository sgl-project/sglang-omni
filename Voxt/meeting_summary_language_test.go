package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// "Same as the app" makes the app's language the main language, for
// summaries too: an English Voxt summarized an English meeting in Chinese
// when the prompt was left to guess (12-03).
func TestMeetingSummaryLanguage(t *testing.T) {
	a, _, _ := newTestApp(t)
	previousLocale := i18n.Locale()
	t.Cleanup(func() { i18n.SetLocale(previousLocale) })
	for _, tc := range []struct{ locale, main, want string }{
		{"en", "", "English"},
		{"zh-Hans", "", "中文"},
		{"en", "ja", "Japanese · 日本語"},
	} {
		i18n.SetLocale(tc.locale)
		a.prefs.General.MainLanguage = tc.main
		if got := a.meetingSummaryLanguage(); got != tc.want {
			t.Errorf("locale %s, main %q: %q, want %q", tc.locale, tc.main, got, tc.want)
		}
	}
}

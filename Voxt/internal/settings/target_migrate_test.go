package settings

import "testing"

// TestMigratePickedTarget: a target an older version saved from a card's menu
// goes back to Automatic, once; one the user sets later stays.
func TestMigratePickedTarget(t *testing.T) {
	for doc, want := range map[string]string{
		`{"version":8,"general":{"otherLanguages":["en","ja"]},"features":{"translate":{"target":"ja"}}}`:                                "",
		`{"version":8,"general":{"otherLanguages":["en","ja"]},"features":{"translate":{"target":"ko"}}}`:                                "ko",
		`{"version":8,"general":{"otherLanguages":["en","ja"]},"features":{"translate":{"target":"ja"}},"setup":{"picksHoldOnce":true}}`: "ja",
	} {
		s, err := Migrate([]byte(doc))
		if err != nil || s.Features.Translate.Target != want || !s.Setup.PicksHoldOnce {
			t.Errorf("%s: target %q, %v", doc, s.Features.Translate.Target, err)
		}
	}
}

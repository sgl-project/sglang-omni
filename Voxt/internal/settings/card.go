package settings

import "encoding/json"

// migrateShowCard puts the features' card switches back to the default in a
// document of before Panel. They left the settings window: where a result
// goes follows the selection and the cursor, and a switch turned on there
// would show a card each time. One written since is the settings file's and
// stays.
func migrateShowCard(data []byte, f *Features) {
	var doc struct {
		Panel json.RawMessage `json:"panel"`
	}
	if json.Unmarshal(data, &doc) != nil || doc.Panel != nil {
		return
	}
	d := Defaults().Features
	f.Transcribe.ShowCard, f.Translate.ShowCard, f.Rewrite.ShowCard = d.Transcribe.ShowCard, d.Translate.ShowCard, d.Rewrite.ShowCard
}

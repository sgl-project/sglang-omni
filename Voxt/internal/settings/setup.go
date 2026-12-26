package settings

import (
	"encoding/json"
	"slices"
)

// Setup: the first-run guide.
type Setup struct {
	Done bool `json:"done,omitempty"`
	// OpeningSeen is the major version whose opening has played.
	OpeningSeen string `json:"openingSeen,omitempty"`
	// Tried is the legacy flag for Home's removed Try area. Keep loading
	// old settings without changing their meaning.
	Tried bool `json:"tried,omitempty"`
	// RewriteBoxOpens counts successful input-box opens, capped at three;
	// RewriteBoxTipDismissed independently hides the guidance for good.
	RewriteBoxOpens        int  `json:"rewriteBoxOpens,omitempty"`
	RewriteBoxTipDismissed bool `json:"rewriteBoxTipDismissed,omitempty"`
	// SessionSwitchTotal counts every session switch and SessionReturns
	// those that came back to a session holding a card: how often people
	// go back and forth (#4005). They stay on this Mac.
	SessionSwitchTotal int `json:"sessionSwitchTotal,omitempty"`
	SessionReturns     int `json:"sessionReturns,omitempty"`
	// TabHintRecordings counts the recordings whose pill could show "Tab
	// to switch mode" and TabHintSwitches the switches made, each up to
	// where the hint stops showing for good (the pill's Tab hint).
	TabHintRecordings int `json:"tabHintRecordings,omitempty"`
	TabHintSwitches   int `json:"tabHintSwitches,omitempty"`
	// SystemAudio is what Voxt last found of macOS's System Audio
	// Recording, which no call reads: "" before it asked, "granted" or
	// "denied" as the helper's self-test heard, "asked" when the test could
	// not tell (Settings → Permissions).
	SystemAudio string `json:"systemAudio,omitempty"`
	// PicksHoldOnce: a language picked on a card or the bar holds for that
	// text only, and Translate's target is the settings page's
	// (migratePickedTarget).
	PicksHoldOnce bool `json:"picksHoldOnce,omitempty"`
}

// migratePickedTarget clears a target an older version saved when a language
// was picked on a card or the bar: nobody could tell it from the settings
// page's. Only one of the user's own languages goes, which Automatic picks
// among.
func migratePickedTarget(data []byte, s *Settings) {
	var doc struct {
		Setup struct {
			PicksHoldOnce bool `json:"picksHoldOnce"`
		} `json:"setup"`
	}
	_ = json.Unmarshal(data, &doc)
	if !doc.Setup.PicksHoldOnce && slices.Contains(s.General.OtherLanguages, s.Features.Translate.Target) {
		s.Features.Translate.Target = ""
	}
	s.Setup.PicksHoldOnce = true
}

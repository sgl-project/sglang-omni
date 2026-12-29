package settings

import "encoding/json"

// Tuning holds the thresholds of the speech pieces, the clean-up and the
// meeting correction (Settings → Experimental). A zero field is Voxt's own value, the constant in the code that
// reads it, so that a document without them needs no migration and the
// requests stay as they were; a value below zero is read as zero, and a
// piece range upside down is the model's own.
type Tuning struct {
	ASR     ASRTuning     `json:"asr,omitzero"`
	Clean   CleanTuning   `json:"clean,omitzero"`
	Meeting MeetingTuning `json:"meeting,omitzero"`
}

// ASRTuning: when a recording is recognised in pieces while it records,
// and where it is cut (internal/omni's Pieces). Each field replaces the
// speech model's own value; Early* are the pieces of a session that
// cleans them up while it records (a service the head start serves).
type ASRTuning struct {
	PiecesAfterSec      int `json:"piecesAfterSec,omitempty"`
	PieceMinSec         int `json:"pieceMinSec,omitempty"`
	PieceMaxSec         int `json:"pieceMaxSec,omitempty"`
	EarlyPiecesAfterSec int `json:"earlyPiecesAfterSec,omitempty"`
	EarlyPieceMinSec    int `json:"earlyPieceMinSec,omitempty"`
	EarlyPieceMaxSec    int `json:"earlyPieceMaxSec,omitempty"`
	PauseMinMS          int `json:"pauseMinMS,omitempty"`
}

// CleanTuning: the dictation clean-up's sizes and switches
// (internal/session's cleanup, livepolish, headstart and earlyclean).
type CleanTuning struct {
	PartWords          int  `json:"partWords,omitempty"`          // a part's most words (300)
	PartsTogether      int  `json:"partsTogether,omitempty"`      // parts asked at once (4)
	EarlyCleanAfterSec int  `json:"earlyCleanAfterSec,omitempty"` // turns from this length (45)
	SeparateParts      bool `json:"separateParts,omitempty"`      // each part alone, not as turns
	CarrySentence      bool `json:"carrySentence,omitempty"`      // a piece's unfinished sentence goes with the next
	LiveBlockChars     int  `json:"liveBlockChars,omitempty"`     // a live block's most characters (300)
	LiveContextChars   int  `json:"liveContextChars,omitempty"`   // the text before it that goes along (300)
	HeadPauseMS        int  `json:"headPauseMS,omitempty"`        // silence before a head start ask (500)
	HeadAsks           int  `json:"headAsks,omitempty"`           // head start asks per recording (20)
	HeadKeep           int  `json:"headKeep,omitempty"`           // head start answers kept (3)
	LiveMaxTerms       int  `json:"liveMaxTerms,omitempty"`       // no live clean-up over these terms (30)
	LiveOnLocalLLM     bool `json:"liveOnLocalLLM,omitempty"`     // live clean-up with a model on this Mac
}

// MeetingTuning: the meeting correction and summary.
type MeetingTuning struct {
	CorrectThinking    string `json:"correctThinking,omitempty"`    // "" = "low"
	SummaryWindowWords int    `json:"summaryWindowWords,omitempty"` // 3,000 words
	OverlapOnLocalLLM  bool   `json:"overlapOnLocalLLM,omitempty"`  // correct during the final pass with a model on this Mac
	AfterStop          bool   `json:"afterStop,omitempty"`          // recognise, correct and summarise only once the meeting ends
	SummaryChars       int    `json:"summaryChars,omitempty"`       // the summary's most characters; 0: 1,200 per 20 minutes, 1,200 to 3,600
	SummaryInWindows   bool   `json:"summaryInWindows,omitempty"`   // summarise in windows even when the model takes the whole meeting
	SummaryLive        string `json:"summaryLive,omitempty"`        // while it records: "" nothing, "warm", "notes", "append" (meeting/summary_live.go)
	SummaryLiveMinutes int    `json:"summaryLiveMinutes,omitempty"` // a part summarised while it records (10 minutes)
}

// UnmarshalJSON reads a summary chunk size set in characters, as the
// beta that counted them saved it (summaryWindowRunes), as a quarter as
// many words: its 12,000 characters are today's 3,000 words.
func (m *MeetingTuning) UnmarshalJSON(b []byte) error {
	type plain MeetingTuning
	var v struct {
		plain
		Runes int `json:"summaryWindowRunes"`
	}
	if err := json.Unmarshal(b, &v); err != nil {
		return err
	}
	*m = MeetingTuning(v.plain)
	if m.SummaryWindowWords == 0 && v.Runes > 0 {
		m.SummaryWindowWords = max(v.Runes/4, 500)
	}
	return nil
}

// Or is v when it is set (above zero), else def: a Tuning field's value.
func Or(v, def int) int {
	if v > 0 {
		return v
	}
	return def
}

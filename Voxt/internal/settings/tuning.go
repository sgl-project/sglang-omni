package settings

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
	CorrectBatchLines  int    `json:"correctBatchLines,omitempty"`  // 250
	CorrectBatchRunes  int    `json:"correctBatchRunes,omitempty"`  // 20,000
	CorrectThinking    string `json:"correctThinking,omitempty"`    // "" = "low"
	CorrectSeparate    bool   `json:"correctSeparate,omitempty"`    // each batch alone, not as turns
	SummaryWindowRunes int    `json:"summaryWindowRunes,omitempty"` // 12,000
	SummarySeparate    bool   `json:"summarySeparate,omitempty"`    // each window alone, then joined, not as turns
	OverlapOnLocalLLM  bool   `json:"overlapOnLocalLLM,omitempty"`  // correct during the final pass with a model on this Mac
	Together           int    `json:"together,omitempty"`           // requests at once to a remote model: 4
	AfterStop          bool   `json:"afterStop,omitempty"`          // recognise, correct and summarise only once the meeting ends
}

// Or is v when it is set (above zero), else def: a Tuning field's value.
func Or(v, def int) int {
	if v > 0 {
		return v
	}
	return def
}

// Meeting is the user's settings for meeting capture (C1-1b+).
package settings

// Meeting holds shortcuts and options for recording a meeting. Zero values
// match Voxt 1.x defaults (mode "" = full meeting, no extra hotkeys).
type Meeting struct {
	Feature
	Mode string `json:"mode,omitempty"` // "" = meeting; subtitles | recording
	// Lang is the language the speech model listens for (a lang code);
	// "" = the main language, as dictation (session.SpeechLang).
	Lang string `json:"lang,omitempty"`
	// NoFinalPass disables the post-meeting re-transcription pass (C1-3a).
	NoFinalPass bool `json:"noFinalPass,omitempty"`
	// NoAutoSummary disables generating a summary when a meeting ends.
	NoAutoSummary bool `json:"noAutoSummary,omitempty"`
	// CorrectionStyle replaces the default transcript-correction rules; empty keeps them.
	CorrectionStyle string `json:"correctionStyle,omitempty"`
	// Speakers identifies system-audio voices with an independent local model.
	// Window screenshots and OCR stay local and only run while recording.
	Speakers bool `json:"speakers,omitempty"`
	// TranslateTarget is the language live translation writes in (a
	// Translate target code); "" = the main language.
	TranslateTarget string `json:"translateTarget,omitempty"`
	// Collapsed keeps the meeting overlay in its compact layout.
	Collapsed bool `json:"collapsed,omitempty"`
	// HideFromSharing hides the overlay from screen sharing.
	HideFromSharing bool `json:"hideFromSharing,omitempty"`
}

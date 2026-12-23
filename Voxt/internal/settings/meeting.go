// Meeting is the user's settings for meeting capture (C1-1b+).
package settings

// Meeting holds shortcuts and options for recording a meeting. Zero values
// match Voxt 1.x defaults (mode "" = full meeting, no extra hotkeys).
type Meeting struct {
	Feature
	Mode string `json:"mode,omitempty"` // "" = meeting; translate | captions | recording; subtitles (system audio only) is kept from before captions
	// Lang is the language the speech model listens for (a lang code);
	// "" = the main language, as dictation (session.SpeechLang).
	Lang string `json:"lang,omitempty"`
	// NoFinalPass disables the post-meeting re-transcription pass (C1-3a).
	NoFinalPass bool `json:"noFinalPass,omitempty"`
	// PowerSavingLiveOnly keeps the live transcript of a power-saving meeting
	// and skips the final pass. Reprocess transcript still runs one.
	PowerSavingLiveOnly bool `json:"powerSavingLiveOnly,omitempty"`
	// NoAutoSummary disables generating a summary when a meeting ends.
	NoAutoSummary bool `json:"noAutoSummary,omitempty"`
	// ExcludeVoiceInputs omits whole microphone segments within recorded
	// personal input windows from summaries only.
	ExcludeVoiceInputs bool `json:"excludeVoiceInputs,omitempty"`
	// CorrectionStyle replaces the default transcript-correction rules; empty keeps them.
	CorrectionStyle string `json:"correctionStyle,omitempty"`
	// LiveSpeakers is separate from the existing opt-in MOSS final pass.
	LiveSpeakers bool `json:"liveSpeakers,omitempty"`
	Speakers     bool `json:"speakers,omitempty"`
	// TranslateTarget is the language live translation writes in (a
	// Translate target code); "" = the main language.
	TranslateTarget     string `json:"translateTarget,omitempty"`
	PresentationSeconds int    `json:"presentationSeconds,omitempty"` // a caption phrase's maximum length, s (0: 3); captions only
	// Collapsed keeps the meeting overlay in its compact layout.
	Collapsed bool `json:"collapsed,omitempty"`
	// NoDetect turns off the notice that offers to record when a meeting
	// app starts using the microphone (internal/meetdetect).
	NoDetect bool `json:"noDetect,omitempty"`
	// AutoStart starts a meeting when one is detected, without asking.
	AutoStart bool `json:"autoStart,omitempty"`
	// HideFromSharing hides the overlay from screen sharing.
	HideFromSharing bool `json:"hideFromSharing,omitempty"`
	// PowerSaving recognises meetings on the Neural Engine with Core ML
	// models such as models.ANECohereNano, instead of the speech model
	// (Settings → Experimental).
	PowerSaving bool `json:"powerSaving,omitempty"`
	// PowerSavingModel is the catalogue id of the Core ML model to use;
	// "" = the recommended one.
	PowerSavingModel string `json:"powerSavingModel,omitempty"`
	// NextContext is what the user wrote for the next meeting (topic,
	// names, terms): the meeting that starts takes it and it is cleared.
	NextContext string `json:"nextContext,omitempty"`
}

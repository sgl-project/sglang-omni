package settings

// DefaultSGLiveStop is the stop shortcut of a fresh SGLive setup.
const DefaultSGLiveStop = "Escape"

// SGLive is the SGLive that this Voxt contains: its own bar and microphone,
// which work the Mac by voice. Tasks have nothing to do with it.
type SGLive struct {
	On bool `json:"on,omitempty"`
	// Shortcut opens the bar with the microphone on, and then turns the
	// microphone on and off. Only a tap; empty keys: off.
	Shortcut Hotkey `json:"shortcut,omitzero"`
	// StopShortcut stops the running task inside the gateway. Empty means
	// DefaultSGLiveStop. It may be the same as Shortcut.
	StopShortcut Hotkey `json:"stopShortcut,omitzero"`
	// ReplySeconds closes a finished caption after this many seconds. Zero keeps
	// it until the next reply, the default.
	ReplySeconds int `json:"replySeconds,omitempty"`
	// Model sees the screen. The zero value: none chosen yet.
	Model TaskModel `json:"model,omitzero"`
	// ToldModel is the Model that the user agreed to send the screen to.
	ToldModel TaskModel `json:"toldModel,omitzero"`
	// ToldRecognizer is the cloud recognizer that the user agreed to send
	// everything to that the open microphone hears.
	ToldRecognizer string `json:"toldRecognizer,omitempty"`
	// ToldRecognizerAddress is the address that ToldRecognizer had then.
	ToldRecognizerAddress string `json:"toldRecognizerAddress,omitempty"`
}

// SGLiveStopShortcut is the stop shortcut the gateway should run with.
func SGLiveStopShortcut(s SGLive) string {
	if s.StopShortcut.Keys != "" {
		return s.StopShortcut.Keys
	}
	return DefaultSGLiveStop
}

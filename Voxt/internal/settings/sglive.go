package settings

// SGLive is the SGLive that this Voxt contains: its own bar and microphone,
// which work the Mac by voice. Tasks have nothing to do with it.
type SGLive struct {
	On bool `json:"on,omitempty"`
	// Shortcut opens the bar with the microphone on, and then turns the
	// microphone on and off. Only a tap; empty keys: off.
	Shortcut Hotkey `json:"shortcut,omitzero"`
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

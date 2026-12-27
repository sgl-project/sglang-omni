package settings

import "cmp"

// SGLiveSteps are the limits offered for the steps of one task; the gateway takes 1 to 100.
var SGLiveSteps = []int{10, DefaultSGLiveSteps, 50, 100}

// DefaultSGLiveSteps is the limit until the user chooses one.
const DefaultSGLiveSteps = 25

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
	// Model sees the screen. The zero value: none chosen yet.
	Model TaskModel `json:"model,omitzero"`
	// ToldModel is the Model that the user agreed to send the screen to.
	ToldModel TaskModel `json:"toldModel,omitzero"`
	// ToldRecognizer is the cloud recognizer that the user agreed to send
	// everything to that the open microphone hears.
	ToldRecognizer string `json:"toldRecognizer,omitempty"`
	// ToldRecognizerAddress is the address that ToldRecognizer had then.
	ToldRecognizerAddress string `json:"toldRecognizerAddress,omitempty"`
	// MaxSteps is one of SGLiveSteps. 0: DefaultSGLiveSteps.
	MaxSteps int `json:"maxSteps,omitempty"`
	// ApproveAll: it asks only before what costs money or cannot be undone.
	ApproveAll bool `json:"approveAll,omitempty"`
	// Polish: a spoken request goes through the text clean-up before it is planned.
	Polish bool `json:"polish,omitempty"`
}

// Steps is how many steps one task may take.
func (s SGLive) Steps() int { return cmp.Or(s.MaxSteps, DefaultSGLiveSteps) }

// SGLiveStopShortcut is the stop shortcut the gateway should run with.
func SGLiveStopShortcut(s SGLive) string {
	if s.StopShortcut.Keys != "" {
		return s.StopShortcut.Keys
	}
	return DefaultSGLiveStop
}

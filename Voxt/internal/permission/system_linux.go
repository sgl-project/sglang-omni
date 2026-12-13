//go:build linux

package permission

import (
	"os"
	"os/exec"
)

// Native returns Linux permissions: PipeWire/PulseAudio microphone access and
// /dev/uinput + /dev/input accessibility for global hotkeys and paste.
func Native() System { return linuxSystem{} }

type linuxSystem struct{}

func (linuxSystem) Microphone() State {
	if _, err := exec.LookPath("pw-record"); err == nil {
		return Granted
	}
	if _, err := exec.LookPath("arecord"); err == nil {
		return Granted
	}
	return Denied
}

func (l linuxSystem) RequestMicrophone(done func(bool)) {
	go done(l.Microphone() == Granted)
}

func (linuxSystem) AccessibilityTrusted() bool {
	f, err := os.OpenFile("/dev/uinput", os.O_WRONLY, 0)
	if err == nil {
		_ = f.Close()
		return true
	}
	return false
}

func (linuxSystem) PromptAccessibility() {}

func (linuxSystem) SpeechRecognition() State { return Denied }

func (linuxSystem) RequestSpeechRecognition(done func(bool)) {
	go done(false)
}

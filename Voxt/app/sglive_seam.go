package main

// What the settings and the rest of the app know of the SGLive in this app
// (docs/sglive.md): sgliveNow, openSGLive, closeSGLive, sgliveChanged and
// sgliveRecognizer in sglive_run*.go. All of it runs on the main thread.

type sglivePhase int

const (
	sgliveClosed sglivePhase = iota
	sgliveStarting
	sgliveOpen
	sgliveFailed
)

// sgliveView is the state of the bar.
type sgliveView struct {
	Phase sglivePhase
	Mic   bool
	// Typing is that the user types in the bar.
	Typing bool
	// Problem is what the user can do about a failure, or about what is
	// missing before a start; empty: nothing is wrong.
	Problem string
	reason  sgliveRunReason // the run's outcome, translated into Problem by sgliveNow
	// Action leads to where Problem is solved, as the button of a notice.
	Action string
	// Missing is the permission of macOS that a start waits for or ended
	// without, as the helper calls it (proto.Permission*).
	Missing string
}

package main

// What the settings and the rest of the app know of the SGLive in this app
// (docs/sglive.md). All of it runs on the main thread.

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
	// Problem is what the user can do about a failure, or about what is
	// missing before a start; empty: nothing is wrong.
	Problem string
	// Missing is the permission of macOS that a start waits for or ended
	// without, as the helper calls it (proto.Permission*).
	Missing string
}

// sgliveShipped reports whether this Voxt contains SGLive. Tests replace it.
var sgliveShipped = func() bool { return false }

func (a *app) sgliveNow() sgliveView { return sgliveView{} }

// openSGLive opens the bar, or tells what is missing.
func (a *app) openSGLive(mic bool) {}

func (a *app) closeSGLive() {}

// sgliveChanged is called after a change of settings.SGLive, of a key or of the
// recognizer: a bar that runs with something else closes.
func (a *app) sgliveChanged() {}

// sgliveRecognizer is the user's recognizer for dictation. cloud: what it hears
// leaves the Mac. ok: it can be used now.
func (a *app) sgliveRecognizer() (id, name string, cloud, ok bool) { return "", "", false, false }

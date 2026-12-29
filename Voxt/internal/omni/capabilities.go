package omni

import "runtime"

// Runs keeps providers outside Omni available. The catalogue, model picker
// and settings transfer share the same backend policy for native models.
func Runs(id string) bool {
	spec, known := Lookup(id)
	return !known || spec.RunsOn(runtime.GOOS)
}

// RunsOn reports whether this model can be served by the target runtime.
// New server kinds need a Windows build and a successful probe before use.
func (s Spec) RunsOn(platform string) bool {
	if platform != "windows" && platform != "linux" {
		return platform == "darwin" || platform == "macos"
	}
	switch s.Kind {
	case kindQwen3ASR, kindSileroVAD, kindXASR, kindParakeet, kindSenseVoice, kindCohere, kindNemotron, kindMoss:
		return true
	case kindWhisper:
		// The same language detector runs before Metal and Windows CUDA
		// decoding. Keep the Linux allow-list until its native smoke passes.
		return platform == "windows" || s.ID == ASRWhisperTurbo
	default:
		return false
	}
}

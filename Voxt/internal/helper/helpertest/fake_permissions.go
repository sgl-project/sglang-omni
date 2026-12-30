package helpertest

import "github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"

// The fake's permissions: what permissions.status reads, and what
// permissions.request grants or, for System Audio Recording, its self-test
// finds (system-audio=).

func (f *fake) permissions() proto.PermissionsResult {
	f.mu.Lock()
	defer f.mu.Unlock()
	return proto.PermissionsResult{Microphone: f.mic, Accessibility: f.trusted, SpeechRecognition: f.speechPerm, ScreenRecording: f.screen, InputMonitoring: f.listens}
}

func (f *fake) requestPermission(m proto.Message) {
	var p proto.PermissionsRequestParams
	m.DecodeParams(&p)
	switch p.Permission {
	case proto.PermissionMicrophone:
		f.mu.Lock()
		if f.mic == proto.PermNotDetermined {
			f.mic = proto.PermGranted
		}
		f.mu.Unlock()
	case proto.PermissionAccessibility, proto.PermissionSystemAudio:
	case proto.PermissionScreenRecording:
		f.mu.Lock()
		f.screen = !f.has("deny-screen")
		f.mu.Unlock()
	case proto.PermissionInputMonitoring:
		f.mu.Lock()
		f.listens = true
		f.mu.Unlock()
	case proto.PermissionSpeechRecognition:
		f.mu.Lock()
		if f.speechPerm == proto.PermNotDetermined {
			f.speechPerm = proto.PermGranted
		}
		f.mu.Unlock()
	default:
		f.fail(m.ID, proto.CodeBadRequest, "Unknown permission %s", p.Permission)
		return
	}
	result := f.permissions()
	if p.Permission == proto.PermissionSystemAudio {
		result.SystemAudio = f.sysAudio
	}
	f.result(m.ID, result)
}

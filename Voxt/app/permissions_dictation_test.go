package main

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// TestPermissionsWithoutDictation: a helper without System dictation (no
// speech.recognize: Windows's) leaves the Speech recognition permission out
// of Settings → Permissions and of the setup guide, where it asked for
// "Mac dictation" that this computer does not have. One with it shows the
// row, as on a Mac.
func TestPermissionsWithoutDictation(t *testing.T) {
	a, fs, tt := newTestApp(t)
	ready := func(methods []string) {
		t.Helper()
		fs.set(helper.Status{State: helper.Ready, PID: 4242, Since: time.Now(),
			Hello: &proto.HelloResult{Protocol: proto.Version, Version: "0.1.0", PID: 4242, Methods: methods}})
		frames(tt)
	}
	windows := helpertest.Methods() // the fake's default: no speech.*
	mac := append(helpertest.Methods(), proto.MethodSpeechRecognize, proto.MethodSpeechAudio)

	ready(windows)
	if !a.permissionsModel().SpeechHidden || !onboardingSpeechHidden(a) {
		t.Error("without speech.recognize the Speech recognition rows are shown")
	}
	a.navigate("/settings/permissions")
	frames(tt)
	if !has(tt, "Microphone") || has(tt, "Speech recognition") || has(tt, "Only for Mac dictation") {
		t.Errorf("without System dictation: %q", firstTexts(tt))
	}

	ready(mac)
	if a.permissionsModel().SpeechHidden || onboardingSpeechHidden(a) {
		t.Error("with speech.recognize the Speech recognition rows are hidden")
	}
	frames(tt)
	if !has(tt, "Speech recognition") {
		t.Errorf("with System dictation: %q", firstTexts(tt))
	}
}

// onboardingSpeechHidden builds the setup guide's permission step as the app
// would, from its permissions and helper.
func onboardingSpeechHidden(a *app) bool {
	return buildOnboardingPermissions(i18n.CurrentTranslator(), onboardingViewStateInput{
		PermissionMic: a.perms.mic, PermissionSpeech: a.perms.speech, NoDictation: a.noSystemDictation(),
	}).SpeechHidden
}

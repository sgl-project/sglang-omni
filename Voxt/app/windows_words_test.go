package main

import (
	"runtime"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

func TestWindowsOpensItsOwnSettings(t *testing.T) {
	for _, pane := range []string{privacyMicrophone, privacyAccessibility, privacySpeech, privacyScreenCapture, privacyAudioCapture, soundInputURL, storageSettingsURL} {
		if got := systemSettingsURLOn("darwin", pane); got != pane {
			t.Errorf("macOS opens %q for %q", got, pane)
		}
		if got := systemSettingsURLOn("windows", pane); !strings.HasPrefix(got, "ms-settings:") {
			t.Errorf("Windows opens %q for %q", got, pane)
		}
	}
}

func TestWindowsAsksForNoSystemAudioPermission(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("Windows only")
	}
	for _, found := range []string{"", proto.PermDenied, "unknown"} {
		if row := systemAudioPermission(i18n.CurrentTranslator(), found, false); !row.Allowed || row.Ask || row.Open {
			t.Errorf("found %q: %+v", found, row)
		}
	}
}

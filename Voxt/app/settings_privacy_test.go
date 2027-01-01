package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// TestPrivacyImageSendingSettingsRemoved: screenshots and copied images
// are supplied by the user, not sent automatically from a Privacy switch.
func TestPrivacyImageSendingSettingsRemoved(t *testing.T) {
	a, _, tt := newTestApp(t)
	openPrivacy(t, a, tt)
	for _, title := range []string{"Sent with a request", "A screenshot of the window", "A picture you copied, with Rewrite"} {
		if hasExact(tt, title) {
			t.Errorf("removed setting %q is still shown", title)
		}
	}
	a.settingsForm.search = "screenshot"
	frames(tt)
	if hasExact(tt, "A screenshot of the window") {
		t.Error("the removed screenshot setting is still in the settings search")
	}
}

// The history setting says what turning it off removes from the menus.
func TestPrivacyHistoryExplainsReopen(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/storage")
	if !has(tt, i18n.Platform("the menu bar and Dock menus", "the tray and taskbar menus")+" do not list cards to reopen") {
		t.Fatalf("no Reopen card privacy explanation: %q", firstTexts(tt))
	}
}

package main

import (
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

type transferPanelHost struct {
	settingsStorageActions
	calls []settingsTransferIntent
}

func (h *transferPanelHost) manageTransfer(in settingsTransferIntent) {
	h.calls = append(h.calls, in)
}

// Exercise the legacy transfer panel directly, without a real library,
// file chooser or keychain. Storage only opens it for an older settings import.
func TestSettingsTransferPanel(t *testing.T) {
	defer i18n.SetLocale(i18n.Locale())
	i18n.SetLocale("en")
	var local settingsStorageLocalUI
	host := &transferPanelHost{}
	s := &settingsTransferViewState{
		Selected: true, Folder: "/shared", Mode: "Send only", Modes: []string{"Send only", "Receive only"},
		Sections: []transferToggleView{{Key: "prompts", Title: "My prompts", Checked: true}},
		History:  []transferToggleView{{Key: "undo-1", Title: "Before import"}},
		Device:   "This device: 0a1b2c3d",
		Devices:  []transferToggleView{{Key: "other", Title: "macOS 4e5f6a7b, revision 2", Checked: true}},
	}
	state := settingsStorageViewState{Transfer: s, Network: settingsStorageNetworkViewState{SourceLabels: []string{"Automatic"}}}
	tt := ui.NewTester(func(c *ui.Context) {
		c.DisableAnimations()
		ui.Column(c).Width(850).Children(func() { transferSettings(c, state.Transfer, host, &local) })
	}, 900, 1200)
	expect := func(label, op, key string) {
		t.Helper()
		host.calls = nil
		click(t, tt, label)
		if len(host.calls) != 1 || host.calls[0].Op != op || host.calls[0].Key != key {
			t.Fatalf("expected %s on %q when clicking %q", op, key, label)
		}
	}
	expect("Settings for another computer", "open", "")
	s.Expanded = true
	expect("My prompts", "toggle", "prompts")
	local.transferPassword = "synthetic-pass"
	if has(tt, local.transferPassword) {
		t.Fatal("unmasked password in panel")
	}
	expect("Import settings…", "import", "")
	if host.calls[0].Password != "synthetic-pass" || local.transferPassword != "" {
		t.Fatal("password must be passed once and cleared")
	}
	expect("Import unencrypted…", "import-unencrypted", "")
	if host.calls[0].Password != "" {
		t.Fatal("unexpected password on legacy import")
	}
	expect("Choose folder…", "folder", "")
	host.calls = nil
	chooseOption(t, tt, "Sync direction", "Receive only")
	if len(host.calls) != 1 || host.calls[0].Op != "mode" || host.calls[0].Value != "Receive only" {
		t.Fatalf("choosing a direction sent %+v", host.calls)
	}
	expect("macOS 4e5f6a7b, revision 2", "device", "other")
	if !has(tt, "/shared") || !has(tt, "This device: 0a1b2c3d") {
		t.Fatal("the sync folder and this device must show")
	}
	for label, op := range map[string]string{"Set up automatic sync": "enable", "Review sync": "sync"} {
		local.transferPassword = "folder-password"
		expect(label, op, "")
		if host.calls[0].Password != "folder-password" || local.transferPassword != "" {
			t.Fatalf("%s must pass the password once and clear it", label)
		}
	}
	s.Folder, host.calls = "", nil
	click(t, tt, "Review sync")
	click(t, tt, "Set up automatic sync")
	if len(host.calls) != 0 {
		t.Fatal("sync needs a folder")
	}
	s.Folder = "/shared"
	local.transferPassword = "unused-before-undo"
	expect("Review undo", "restore", "undo-1")
	s.Review = true
	s.Confirm = "Apply settings"
	s.Changes = []transferChangeView{{
		Key: "rewrite", Title: "Rewrite", Current: "Original", Incoming: "Replacement", Conflict: true,
	}}
	if !has(tt, "On this device: Original") || !has(tt, "Incoming: Replacement") {
		t.Fatal("review needs both values")
	}
	if local.transferPassword != "" {
		t.Fatal("the password field is hidden during review, discard unused input")
	}
	expect("Keep local", "local", "rewrite")
	expect("Use incoming", "remote", "rewrite")
	expect("Cancel", "cancel", "")
	s.CanApply = true
	expect("Apply settings", "confirm", "")
	i18n.SetLocale("zh-Hans")
	expect("使用传入版本", "remote", "rewrite")
	expect("保留本机", "local", "rewrite")
	s.Review = false
	expect("预览撤销", "restore", "undo-1")
	local.transferPassword = "unused-before-retry"
	s.RetryStop = true
	if has(tt, "预览撤销") {
		t.Fatal("retrying stop must take precedence over other operations")
	}
	expect("重试关闭同步", "stop", "")
	if local.transferPassword != "" {
		t.Fatal("retry kept a password that was never submitted")
	}
	i18n.SetLocale("en")
	s.RetryStop, s.Enabled = false, true
	local.transferPassword = "unrelated-file-password"
	expect("Turn off sync", "stop", "")
	local.transferPassword = "unrelated-file-password"
	expect("Review sync", "sync", "")
	if host.calls[0].Password != "" || local.transferPassword != "" {
		t.Fatal("an active sync must use its saved credential")
	}
	if has(tt, "Set up automatic sync") {
		t.Fatal("sync is already set up")
	}
	local.transferPassword = "clear-on-close"
	expect("Close", "close", "")
	if local.transferPassword != "" {
		t.Fatal("password retained on close")
	}
}

func TestSettingsTransferDemoPrivacy(t *testing.T) {
	var h meetingDemoHost
	h.manageTransfer(settingsTransferIntent{
		Op: "approve", Key: "private-rule", Value: "private-service", Password: "synthetic-pass",
	})
	if len(h.calls) != 1 || h.calls[0] != "manageTransfer approve" {
		t.Fatal("log only the operation, never a device, rule, address or password")
	}
}

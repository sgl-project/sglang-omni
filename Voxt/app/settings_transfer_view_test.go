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

// Exercise the same Storage entry point that a desktop with the transfer
// controller uses, without a real library, file chooser or keychain.
func TestSettingsTransferPanel(t *testing.T) {
	defer i18n.SetLocale(i18n.Locale())
	i18n.SetLocale("en")
	var local settingsStorageLocalUI
	host := &transferPanelHost{}
	s := &settingsTransferViewState{
		Selected: true, Folder: "/shared", Mode: "Send only", Modes: []string{"Send only", "Receive only"},
		Sections: []transferToggleView{{Key: "prompts", Title: "My prompts", Checked: true}},
		History:  []transferToggleView{{Key: "undo-1", Title: "Before import"}},
	}
	state := settingsStorageViewState{Transfer: s}
	tt := ui.NewTester(func(c *ui.Context) {
		c.DisableAnimations()
		ui.Column(c).Width(850).Children(func() { storageSettings(c, state, host, &local) })
	}, 900, 1200)
	expect := func(label, op, key string) {
		t.Helper()
		host.calls = nil
		click(t, tt, label)
		if len(host.calls) != 1 || host.calls[0].Op != op || host.calls[0].Key != key {
			t.Fatalf("expected %s on %q when clicking %q", op, key, label)
		}
	}
	expect("Manage sync…", "open", "")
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
	local.transferPassword = "unused-before-undo"
	expect("Review undo", "restore", "undo-1")
	s.Review = true
	s.Confirm = "Apply settings"
	s.Changes = []transferChangeView{{
		Key: "rewrite", Title: "Rewrite", Current: "Original", Incoming: "Replacement", Conflict: true,
	}}
	if !has(tt, "On this device · Original") || !has(tt, "Incoming · Replacement") {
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
	expect("Review sync", "sync", "")
	if host.calls[0].Password != "" || local.transferPassword != "" {
		t.Fatal("an active sync must use its saved credential")
	}
	expect("Turn off sync", "stop", "")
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

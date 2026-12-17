package main

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/transfer"
)

// Two independent controllers and libraries, sharing only encrypted device
// packets. Deliver watch ticks synchronously to control concurrent edits.
func TestSettingsTransferPeerCycle(t *testing.T) {
	left, _, _ := newTestApp(t)
	right, _, _ := newTestApp(t)
	folder := t.TempDir()
	prev := transferSecret
	keys := map[string]*testTransferCredential{}
	transferSecret = func(id string) transferCredential {
		if keys[id] == nil {
			keys[id] = &testTransferCredential{}
		}
		return keys[id]
	}
	t.Cleanup(func() { transferSecret = prev })
	action := func(a *app, op string) { a.manageTransfer(settingsTransferIntent{Op: op}) }
	edit := func(a *app, prompt string) {
		a.updateSettings(func(s *settings.Settings) { s.Features.Rewrite.Prompt = prompt })
	}
	expect := func(a *app, text string) {
		t.Helper()
		if a.prefs.Features.Rewrite.Prompt != text || a.lib.settings.Get().Features.Rewrite.Prompt != text {
			t.Fatal("unexpected live prompt", a.transferUI.status)
		}
	}
	enable := func(a *app, mic string) {
		t.Helper()
		a.updateSettings(func(s *settings.Settings) {
			s.Audio.Devices = []string{mic}
			s.Features.Rewrite.Prompt = "common"
		})
		action(a, "open")
		a.transferUI.config.Folder = folder
		a.transferUI.config.Sections = []string{transfer.Prompts}
		a.manageTransfer(settingsTransferIntent{Op: "enable", Password: "synthetic-peer-code"})
		d := a.transferUI.draft
		if d == nil || !d.valid {
			t.Fatal("enable preview", a.transferUI.status)
		}
		action(a, "confirm")
		if !a.transferUI.config.Enabled || a.transferUI.device == "" || a.transferUI.warning {
			t.Fatal("pairing", a.transferUI.status)
		}
	}
	enable(left, "Mac mic")
	enable(right, "Windows mic")
	left.transferTick()
	peer := left.transferUI.device
	if peer == right.transferUI.device || len(right.transferUI.devices) != 1 || right.transferUI.devices[0].ID != peer {
		t.Fatal("peer identity not available")
	}
	edit(left, "first edit")
	left.transferTick()
	right.transferTick()
	expect(right, "first edit")
	right.manageTransfer(settingsTransferIntent{Op: "device", Key: peer})
	edit(left, "temporarily ignored")
	left.transferTick()
	right.transferTick()
	expect(right, "first edit")
	right.manageTransfer(settingsTransferIntent{Op: "device", Key: peer})
	expect(right, "temporarily ignored")
	left.transferTick()

	edit(left, "left private edit")
	edit(right, "right private edit")
	left.transferTick()
	right.transferTick()
	expect(right, "right private edit")
	if d := right.transferUI.draft; d == nil || d.valid || d.plan.Count(transfer.Conflict) != 1 {
		t.Fatal("missing conflict", right.transferUI.status)
	}
	action(right, "remote-all")
	action(right, "confirm")
	expect(right, "left private edit")
	if right.transferUI.draft != nil || right.transferUI.warning {
		t.Fatal("pending review", right.transferUI.status)
	}
	left.transferTick()
	edit(right, "return trip")
	right.transferTick()
	left.transferTick()
	expect(left, "return trip")
	if !slices.Equal(left.prefs.Audio.Devices, []string{"Mac mic"}) || !slices.Equal(right.prefs.Audio.Devices, []string{"Windows mic"}) {
		t.Fatal("crossed microphone preferences")
	}
	files, err := os.ReadDir(folder)
	if err != nil || len(files) != 2 {
		t.Fatal("unexpected shared files", err)
	}
	for _, file := range files {
		raw, err := os.ReadFile(filepath.Join(folder, file.Name()))
		if err != nil || !bytes.HasPrefix(raw, []byte("VOXT-SEALED-1")) || bytes.Contains(raw, []byte("return trip")) {
			t.Fatal("unsafe packet", err)
		}
	}
	for _, a := range []*app{left, right} {
		account := a.transferUI.config.Account
		action(a, "stop")
		if a.transferUI.config.Enabled || a.transferUI.config.Account != "" || keys[account] == nil || keys[account].value != "" {
			t.Fatal("stored password survived stop")
		}
	}
}

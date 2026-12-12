//go:build linux

package main

import (
	"bytes"
	"context"
	"image"
	"image/jpeg"
	_ "image/png"
	"os/exec"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// Use right Control for native Linux shortcuts. The common XKB swaps used
// with Toshy change left Control, Alt or Super.
func clipboardModifiers(front proto.App) []uint16 {
	if isTerminalApp(front) {
		return []uint16{keyRightCtrl, keyLeftShift}
	}
	return []uint16{keyRightCtrl}
}

func (s *server) handleTextFocus(m proto.Message) {
	front := s.apps.frontmost()
	res := proto.FocusResult{
		PID:      front.PID,
		Role:     "AXTextArea",
		Editable: true,
	}
	if front.PID > 0 {
		res.App = &front
	}
	s.reply(m.ID, res)
}

func (s *server) handleTextSelection(m proto.Message) {
	var p proto.SelectionParams
	if err := m.DecodeParams(&p); err != nil {
		s.replyErr(m.ID, proto.Errorf(proto.CodeBadRequest, "bad textio.selection params: %v", err))
		return
	}
	start := time.Now()
	steps := []string{}

	// PRIMARY can belong to an unrelated app and outlive its selection.
	// Report only selection copied from the current target.
	if !p.AllowCopy {
		s.reply(m.ID, proto.SelectionResult{
			Via:   proto.ViaNone,
			MS:    msSince(start),
			Steps: steps,
		})
		return
	}

	s.clipboardMu.Lock()
	defer s.clipboardMu.Unlock()
	front := s.apps.frontmost()
	timeout := 300 * time.Millisecond
	if p.CopyTimeoutMS > 0 {
		timeout = time.Duration(p.CopyTimeoutMS) * time.Millisecond
	}
	orig, hadOrig := readWaylandClipboard()
	marker := "__voxt_probe_" + time.Now().Format("150405.000000")
	if err := writeWaylandClipboard(marker); err != nil {
		s.reply(m.ID, proto.SelectionResult{Via: proto.ViaNone, MS: msSince(start), Steps: []string{"clipboard-probe-failed"}})
		return
	}
	time.Sleep(20 * time.Millisecond)

	if s.apps.frontmost().PID != front.PID {
		restoreClipboard(marker, orig, hadOrig)
		s.reply(m.ID, proto.SelectionResult{Via: proto.ViaNone, MS: msSince(start), Steps: []string{"focus-changed"}})
		return
	}
	if err := s.uinput.sendCombo(clipboardModifiers(front), keyC); err != nil {
		restoreClipboard(marker, orig, hadOrig)
		steps = append(steps, "uinput-copy-failed")
		s.reply(m.ID, proto.SelectionResult{Via: proto.ViaNone, MS: msSince(start), Steps: steps})
		return
	}

	deadline := time.Now().Add(timeout)
	var copied string
	changed := false
	for time.Now().Before(deadline) {
		time.Sleep(25 * time.Millisecond)
		cur, ok := readWaylandClipboard()
		if ok && cur != marker {
			copied = cur
			changed = true
			break
		}
	}
	if changed {
		restoreClipboard(copied, orig, hadOrig)
	} else {
		restoreClipboard(marker, orig, hadOrig)
	}
	if changed && strings.TrimSpace(copied) != "" {
		steps = append(steps, "copy")
		s.reply(m.ID, proto.SelectionResult{Text: copied, Via: proto.ViaCopy, MS: msSince(start), Steps: steps})
		return
	}
	steps = append(steps, "copy-unchanged")
	s.reply(m.ID, proto.SelectionResult{Via: proto.ViaNone, MS: msSince(start), Steps: steps})
}

func (s *server) handleTextPaste(m proto.Message) {
	var p proto.PasteParams
	if err := m.DecodeParams(&p); err != nil {
		s.replyErr(m.ID, proto.Errorf(proto.CodeBadRequest, "bad textio.paste params: %v", err))
		return
	}
	start := time.Now()
	s.clipboardMu.Lock()
	defer s.clipboardMu.Unlock()
	front := s.apps.frontmost()
	if p.TargetPID != 0 && p.TargetPID != front.PID {
		s.reply(m.ID, proto.PasteResult{Front: &front, MS: msSince(start)})
		return
	}
	orig, hadOrig := readWaylandClipboard()

	if err := writeWaylandClipboard(p.Text); err != nil {
		s.replyErr(m.ID, proto.Errorf(proto.CodeInternal, "wl-copy failed: %v", err))
		return
	}
	time.Sleep(80 * time.Millisecond)

	front = s.apps.frontmost()
	if p.TargetPID != 0 && p.TargetPID != front.PID {
		restoreClipboard(p.Text, orig, hadOrig)
		s.reply(m.ID, proto.PasteResult{Front: &front, MS: msSince(start)})
		return
	}
	if err := s.uinput.sendCombo(clipboardModifiers(front), keyV); err != nil {
		restoreClipboard(p.Text, orig, hadOrig)
		s.replyErr(m.ID, proto.Errorf(proto.CodePermissionDenied, "uinput paste failed: %v", err))
		return
	}

	pressSkipped := false
	if len(p.Press) > 0 {
		delay := 120 * time.Millisecond
		if p.PressDelayMS > 0 {
			delay = time.Duration(p.PressDelayMS) * time.Millisecond
		}
		time.Sleep(delay)
		for _, kp := range p.Press {
			if s.apps.frontmost().PID != front.PID {
				pressSkipped = true
				break
			}
			if evKeyCode, ok := kvkToEvdev[kp.Key]; ok {
				var kmods []uint16
				for _, mName := range kp.Modifiers {
					if mc := modToEvdev(mName); mc != 0 {
						kmods = append(kmods, mc)
					}
				}
				_ = s.uinput.sendCombo(kmods, evKeyCode)
				time.Sleep(25 * time.Millisecond)
			}
		}
	}

	restored := false
	taken := false
	if !p.KeepClipboard && hadOrig {
		restoreDelay := 500 * time.Millisecond
		if p.RestoreDelayMS > 0 {
			restoreDelay = time.Duration(p.RestoreDelayMS) * time.Millisecond
		}
		time.Sleep(restoreDelay)
		restored, taken = restoreClipboard(p.Text, orig, hadOrig)
	}

	res := proto.PasteResult{
		Posted:         true,
		PressSkipped:   pressSkipped,
		Restored:       restored,
		ClipboardTaken: taken,
		MS:             msSince(start),
	}
	if p.VerifyMS > 0 {
		res.Check = proto.CheckUnknown
	}
	s.reply(m.ID, res)
}

func (s *server) handleClipboardImage(m proto.Message) {
	var p proto.ClipboardImageParams
	_ = m.DecodeParams(&p)
	typesOut, err := exec.Command("wl-paste", "--list-types").Output()
	if err != nil {
		s.reply(m.ID, proto.ClipboardImageResult{})
		return
	}
	types := string(typesOut)
	if strings.Contains(types, "text/plain") {
		s.reply(m.ID, proto.ClipboardImageResult{})
		return
	}
	var mimeType string
	for _, cand := range []string{"image/png", "image/jpeg"} {
		if strings.Contains(types, cand) {
			mimeType = cand
			break
		}
	}
	if mimeType == "" {
		s.reply(m.ID, proto.ClipboardImageResult{})
		return
	}
	raw, err := exec.Command("wl-paste", "--type", mimeType).Output()
	if err != nil || len(raw) == 0 {
		s.reply(m.ID, proto.ClipboardImageResult{})
		return
	}
	if len(raw) > 32<<20 {
		s.reply(m.ID, proto.ClipboardImageResult{TooLarge: true})
		return
	}
	img, _, err := image.Decode(bytes.NewReader(raw))
	if err != nil {
		s.reply(m.ID, proto.ClipboardImageResult{})
		return
	}
	var out bytes.Buffer
	if err := jpeg.Encode(&out, img, &jpeg.Options{Quality: 70}); err != nil {
		s.reply(m.ID, proto.ClipboardImageResult{})
		return
	}
	s.reply(m.ID, proto.ClipboardImageResult{JPEG: out.Bytes()})
}

func readWaylandClipboard() (string, bool) {
	ctx, cancel := context.WithTimeout(context.Background(), 400*time.Millisecond)
	defer cancel()
	out, err := exec.CommandContext(ctx, "wl-paste", "--no-newline").Output()
	if err != nil {
		return "", false
	}
	return string(out), true
}

func restoreClipboard(owned, original string, hadOriginal bool) (restored, taken bool) {
	current, ok := readWaylandClipboard()
	if !ok || current != owned {
		return false, ok
	}
	if !hadOriginal {
		original = ""
	}
	return writeWaylandClipboard(original) == nil, false
}

func writeWaylandClipboard(text string) error {
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	if text == "" {
		return exec.CommandContext(ctx, "wl-copy", "--clear").Run()
	}
	cmd := exec.CommandContext(ctx, "wl-copy", "--type", "text/plain;charset=utf-8")
	cmd.Stdin = strings.NewReader(text)
	return cmd.Run()
}

func isTerminalApp(app proto.App) bool {
	s := strings.ToLower(app.BundleID + " " + app.Name)
	for _, term := range []string{"terminal", "ptyxis", "kitty", "alacritty", "wezterm", "konsole", "foot", "ghostty", "warp"} {
		if strings.Contains(s, term) {
			return true
		}
	}
	return false
}

func msSince(t time.Time) float64 {
	return float64(time.Since(t).Microseconds()) / 1000.0
}

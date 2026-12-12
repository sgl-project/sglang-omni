//go:build linux

package main

import (
	"fmt"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

type recordOutcome struct {
	keys string
	err  *proto.Error
}

func (s *server) handleHotkeyRecord(m proto.Message) {
	var p proto.HotkeyRecordParams
	if err := m.DecodeParams(&p); err != nil {
		s.replyErr(m.ID, proto.Errorf(proto.CodeBadRequest, "bad hotkey.record params: %v", err))
		return
	}
	timeout := 15 * time.Second
	if p.TimeoutSeconds > 0 {
		timeout = time.Duration(p.TimeoutSeconds * float64(time.Second))
	}
	out := s.hotkeys.record(timeout)
	if out.err != nil {
		s.replyErr(m.ID, out.err)
		return
	}
	s.reply(m.ID, proto.HotkeyRecordResult{Keys: out.keys})
}

func (h *hotkeyMonitor) record(timeout time.Duration) recordOutcome {
	h.mu.Lock()
	h.ensureDevicesLocked()
	if !h.accessOK {
		h.mu.Unlock()
		return recordOutcome{err: proto.Errorf(proto.CodePermissionDenied, "cannot read /dev/input/event*")}
	}
	ch := make(chan recordOutcome, 1)
	h.recCh = ch
	timer := time.AfterFunc(timeout, func() {
		h.mu.Lock()
		defer h.mu.Unlock()
		if h.recCh == ch {
			h.recCh = nil
			ch <- recordOutcome{err: proto.Errorf(proto.CodeTimeout, "timed out waiting for shortcut")}
		}
	})
	h.recCancel = func() {
		timer.Stop()
		if h.recCh == ch {
			h.recCh = nil
			ch <- recordOutcome{err: proto.Errorf(proto.CodeCancelled, "cancelled")}
		}
	}
	h.mu.Unlock()
	out := <-ch
	timer.Stop()
	return out
}

func (h *hotkeyMonitor) cancelRecord() {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.recCancel != nil {
		h.recCancel()
		h.recCancel = nil
	}
}

func (h *hotkeyMonitor) finishRecordLocked(keys string) {
	if h.recCh == nil {
		return
	}
	ch := h.recCh
	h.recCh = nil
	h.recCancel = nil
	if keys == "" {
		ch <- recordOutcome{err: proto.Errorf(proto.CodeCancelled, "empty shortcut")}
		return
	}
	ch <- recordOutcome{keys: keys}
}

func formatRecordedChord(mods map[string]string, kvk, btn *int) string {
	var parts []string
	order := []struct {
		fam, name string
	}{
		{proto.ModFn, "Fn"},
		{proto.ModControl, "Control"},
		{proto.ModOption, "Option"},
		{proto.ModShift, "Shift"},
		{proto.ModCommand, "Command"},
	}
	for _, o := range order {
		side, ok := mods[o.fam]
		if !ok {
			continue
		}
		if kvk == nil && btn == nil && (side == proto.SideLeft || side == proto.SideRight) {
			prefix := "Left "
			if side == proto.SideRight {
				prefix = "Right "
			}
			parts = append(parts, prefix+o.name)
		} else {
			parts = append(parts, o.name)
		}
	}
	if kvk != nil {
		if name, ok := kvkToName[*kvk]; ok {
			parts = append(parts, name)
		}
	} else if btn != nil {
		parts = append(parts, fmt.Sprintf("Mouse%d", *btn+1))
	}
	return strings.Join(parts, "+")
}

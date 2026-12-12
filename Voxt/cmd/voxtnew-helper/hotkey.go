//go:build linux

package main

import (
	"os"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

type hotkeyMonitor struct {
	srv *server

	mu         sync.Mutex
	closed     bool
	installed  bool
	accessOK   bool
	sequence   uint64
	generation int64
	active     bool
	bindings   []proto.HotkeyBinding
	cancelBind *proto.HotkeyBinding
	doubleTap  time.Duration
	longPress  time.Duration
	tapMax     time.Duration
	eventsSeen int
	openDevs   map[string]*os.File
	deviceScan chan struct{}

	// Modifier and chord tracking.
	pressedMods   map[string]map[string]bool // family -> side -> down
	chordMods     map[string]string          // family -> side seen in current mod-only chord
	chordStart    time.Time
	chordSpoiled  bool
	longFiredID   string
	longTimer     *time.Timer
	pendingTapID  string
	pendingTapAt  time.Time
	pendingTapTmr *time.Timer
	activeKeyLP   map[uint16]string // evdev code -> binding ID for active key/mouse longPress

	// Hotkey recorder state.
	recCh     chan recordOutcome
	recCancel func()
}

func newHotkeyMonitor(srv *server) *hotkeyMonitor {
	return &hotkeyMonitor{
		srv:         srv,
		doubleTap:   500 * time.Millisecond,
		longPress:   300 * time.Millisecond,
		tapMax:      1500 * time.Millisecond,
		openDevs:    map[string]*os.File{},
		pressedMods: map[string]map[string]bool{},
		chordMods:   map[string]string{},
		activeKeyLP: map[uint16]string{},
	}
}

func (s *server) handleHotkeyConfigure(m proto.Message) {
	var p proto.HotkeyConfigureParams
	if err := m.DecodeParams(&p); err != nil {
		s.replyErr(m.ID, proto.Errorf(proto.CodeBadRequest, "bad hotkey.configure params: %v", err))
		return
	}
	st := s.hotkeys.configure(p)
	s.reply(m.ID, st)
}

func (h *hotkeyMonitor) configure(p proto.HotkeyConfigureParams) proto.HotkeyStatus {
	h.mu.Lock()
	defer h.mu.Unlock()
	if p.Sequence > 0 {
		if p.Sequence < h.sequence {
			return h.statusLocked()
		}
		h.sequence = p.Sequence
	} else if p.Generation > 0 && p.Generation < h.generation {
		return h.statusLocked()
	}
	if p.Generation > 0 {
		h.generation = p.Generation
	}
	h.bindings = append([]proto.HotkeyBinding(nil), p.Bindings...)
	h.cancelBind = p.Cancel
	h.active = p.Active
	if p.DoubleTapMS > 0 {
		h.doubleTap = time.Duration(p.DoubleTapMS * float64(time.Millisecond))
	}
	if p.LongPressMS > 0 {
		h.longPress = time.Duration(p.LongPressMS * float64(time.Millisecond))
	}
	if p.TapMaxMS > 0 {
		h.tapMax = time.Duration(p.TapMaxMS * float64(time.Millisecond))
	}
	if len(h.bindings) == 0 && h.cancelBind == nil {
		h.stopDevicesLocked()
	} else {
		h.ensureDevicesLocked()
	}
	return h.statusLocked()
}

func (h *hotkeyMonitor) status() proto.HotkeyStatus {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.statusLocked()
}

func (h *hotkeyMonitor) statusLocked() proto.HotkeyStatus {
	return proto.HotkeyStatus{
		Installed:     h.installed,
		Accessibility: h.accessOK || canReadInputEvents(),
		Bindings:      len(h.bindings),
		Events:        h.eventsSeen,
	}
}

func (h *hotkeyMonitor) onKey(code uint16, down bool) {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.eventsSeen++

	if fam, side, isMod := evdevModifier(code); isMod {
		h.onModifierLocked(fam, side, down)
		return
	}
	if btn, isBtn := evdevMouseButton(code); isBtn {
		h.onNonModLocked(code, nil, &btn, down)
		return
	}
	if code == btnLeft || code == btnRight {
		if down {
			h.spoilChordLocked()
		}
		return
	}
	if kvk, ok := evdevToKVK[code]; ok {
		h.onNonModLocked(code, &kvk, nil, down)
		return
	}
	if down {
		h.spoilChordLocked()
	}
}

func (h *hotkeyMonitor) onModifierLocked(fam, side string, down bool) {
	if h.pressedMods[fam] == nil {
		h.pressedMods[fam] = map[string]bool{}
	}
	wasEmpty := h.totalPressedModsLocked() == 0
	if down {
		h.pressedMods[fam][side] = true
		if wasEmpty {
			h.chordMods = map[string]string{fam: side}
			h.chordStart = time.Now()
			h.chordSpoiled = false
			h.longFiredID = ""
		} else if !h.chordSpoiled {
			h.chordMods[fam] = side
		}
		h.armModLongPressLocked()
		return
	}

	delete(h.pressedMods[fam], side)
	if h.longTimer != nil {
		h.longTimer.Stop()
		h.longTimer = nil
	}
	if h.longFiredID != "" && h.totalPressedModsLocked() == 0 {
		id := h.longFiredID
		held := float64(time.Since(h.chordStart).Microseconds()) / 1000.0
		h.longFiredID = ""
		h.emitLocked(id, proto.PhaseUp, proto.BehaviorLongPress, held)
		return
	}
	if h.totalPressedModsLocked() > 0 {
		return
	}
	if h.chordSpoiled || len(h.chordMods) == 0 {
		h.chordMods = map[string]string{}
		return
	}
	chord := h.chordMods
	held := time.Since(h.chordStart)
	h.chordMods = map[string]string{}
	if h.recCh != nil {
		h.finishRecordLocked(formatRecordedChord(chord, nil, nil))
		return
	}
	if held > h.tapMax {
		return
	}
	h.matchModReleaseLocked(chord, float64(held.Microseconds())/1000.0)
}

func (h *hotkeyMonitor) onNonModLocked(code uint16, kvk, btn *int, down bool) {
	if down {
		h.spoilChordLocked()
		if h.recCh != nil {
			h.finishRecordLocked(formatRecordedChord(h.currentModSidesLocked(), kvk, btn))
			return
		}
		if h.active && h.cancelBind != nil && h.matchesBindLocked(*h.cancelBind, kvk, btn) {
			h.emitLocked(proto.HotkeyCancel, proto.PhaseTrigger, proto.BehaviorTap, 0)
			return
		}
		for _, b := range h.bindings {
			if !h.matchesBindLocked(b, kvk, btn) {
				continue
			}
			switch b.Behavior {
			case proto.BehaviorTap:
				h.emitLocked(b.ID, proto.PhaseTrigger, proto.BehaviorTap, 0)
				return
			case proto.BehaviorLongPress:
				h.activeKeyLP[code] = b.ID
				h.emitLocked(b.ID, proto.PhaseDown, proto.BehaviorLongPress, 0)
				return
			}
		}
		return
	}
	if id, ok := h.activeKeyLP[code]; ok {
		delete(h.activeKeyLP, code)
		h.emitLocked(id, proto.PhaseUp, proto.BehaviorLongPress, 0)
	}
}

func (h *hotkeyMonitor) spoilChordLocked() {
	h.chordSpoiled = true
	if h.longTimer != nil {
		h.longTimer.Stop()
		h.longTimer = nil
	}
}

func (h *hotkeyMonitor) totalPressedModsLocked() int {
	n := 0
	for _, sides := range h.pressedMods {
		n += len(sides)
	}
	return n
}

func (h *hotkeyMonitor) currentModSidesLocked() map[string]string {
	out := map[string]string{}
	for fam, sides := range h.pressedMods {
		for s := range sides {
			out[fam] = s
			break
		}
	}
	return out
}

func (h *hotkeyMonitor) armModLongPressLocked() {
	if h.longTimer != nil {
		h.longTimer.Stop()
		h.longTimer = nil
	}
	if h.chordSpoiled || h.longFiredID != "" {
		return
	}
	for _, b := range h.bindings {
		if b.Key != nil || b.Button != nil || b.Behavior != proto.BehaviorLongPress {
			continue
		}
		if matchModMap(b.Modifiers, h.chordMods) {
			id := b.ID
			h.longTimer = time.AfterFunc(h.longPress, func() {
				h.mu.Lock()
				defer h.mu.Unlock()
				if h.chordSpoiled || h.longFiredID != "" || !matchModMap(b.Modifiers, h.chordMods) {
					return
				}
				h.longFiredID = id
				held := float64(time.Since(h.chordStart).Microseconds()) / 1000.0
				h.emitLocked(id, proto.PhaseDown, proto.BehaviorLongPress, held)
			})
			return
		}
	}
}

func (h *hotkeyMonitor) matchModReleaseLocked(chord map[string]string, heldMS float64) {
	if h.active && h.cancelBind != nil && h.cancelBind.Key == nil && h.cancelBind.Button == nil && matchModMap(h.cancelBind.Modifiers, chord) {
		h.emitLocked(proto.HotkeyCancel, proto.PhaseTrigger, proto.BehaviorTap, heldMS)
		return
	}
	var tapID, dblID string
	for _, b := range h.bindings {
		if b.Key != nil || b.Button != nil || !matchModMap(b.Modifiers, chord) {
			continue
		}
		if b.Behavior == proto.BehaviorTap {
			tapID = b.ID
		} else if b.Behavior == proto.BehaviorDoubleTap {
			dblID = b.ID
		}
	}
	if dblID != "" && h.pendingTapID != "" && time.Since(h.pendingTapAt) <= h.doubleTap {
		if h.pendingTapTmr != nil {
			h.pendingTapTmr.Stop()
			h.pendingTapTmr = nil
		}
		h.pendingTapID = ""
		h.emitLocked(dblID, proto.PhaseTrigger, proto.BehaviorDoubleTap, heldMS)
		return
	}
	if tapID != "" && (dblID == "" || h.active) {
		h.emitLocked(tapID, proto.PhaseTrigger, proto.BehaviorTap, heldMS)
		return
	}
	if tapID != "" || dblID != "" {
		h.pendingTapID = tapID
		h.pendingTapAt = time.Now()
		if h.pendingTapTmr != nil {
			h.pendingTapTmr.Stop()
		}
		if tapID != "" {
			fireID := tapID
			h.pendingTapTmr = time.AfterFunc(h.doubleTap, func() {
				h.mu.Lock()
				defer h.mu.Unlock()
				if h.pendingTapID == fireID {
					h.pendingTapID = ""
					h.emitLocked(fireID, proto.PhaseTrigger, proto.BehaviorTap, heldMS)
				}
			})
		}
	}
}

func (h *hotkeyMonitor) matchesBindLocked(b proto.HotkeyBinding, kvk, btn *int) bool {
	if kvk != nil {
		if b.Key == nil || *b.Key != *kvk {
			return false
		}
	} else if btn != nil {
		if b.Button == nil || *b.Button != *btn {
			return false
		}
	} else {
		return false
	}
	return matchModMap(b.Modifiers, h.currentModSidesLocked())
}

func matchModMap(want, have map[string]string) bool {
	if len(want) != len(have) {
		return false
	}
	for fam, wantSide := range want {
		haveSide, ok := have[fam]
		if !ok {
			return false
		}
		if wantSide != proto.SideAny && wantSide != haveSide {
			return false
		}
	}
	return true
}

func (h *hotkeyMonitor) emitLocked(binding, phase, behavior string, heldMS float64) {
	front := h.srv.apps.frontmost()
	ev := proto.HotkeyEventParams{
		Binding:    binding,
		Phase:      phase,
		Behavior:   behavior,
		HeldMS:     heldMS,
		T:          h.srv.monoMS(),
		Generation: h.generation,
	}
	if front.PID > 0 {
		ev.Front = &front
	}
	h.srv.notify(proto.MethodHotkeyEvent, ev)
}

//go:build windows

package main

import "github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"

const modifierOptionMask = modifierLeftOption | modifierRightOption

func bindingUsesOption(binding *recognizedBinding) bool {
	if binding == nil {
		return false
	}
	_, usesOption := binding.Modifiers[proto.ModOption]
	return usesOption
}

func (recognizer *hotkeyRecognizer) matchesMenuMaskChord(chord modifierMask, timeMS float64) bool {
	if recognizer.spoiled || recognizer.altUnswallowedKey || timeMS-recognizer.chordStartMS > recognizer.config.tapMaxMS {
		return false
	}
	if recognizer.config.active && recognizer.config.cancel != nil {
		if _, isPress := recognizer.config.cancel.press(); !isPress && bindingUsesOption(recognizer.config.cancel) && bindingMatchesChord(recognizer.config.cancel, chord) {
			return true
		}
	}
	for _, index := range recognizer.config.chordOrder {
		binding := &recognizer.config.bindings[index]
		if !bindingUsesOption(binding) || !bindingMatchesChord(binding, chord) {
			continue
		}
		if binding.Behavior == proto.BehaviorTap || binding.Behavior == proto.BehaviorDoubleTap {
			return true
		}
	}
	return false
}

func (recognizer *hotkeyRecognizer) shouldMaskPartialAltRelease(timeMS float64) bool {
	if recognizer.altUnswallowedKey {
		return false
	}
	if recognizer.longFired != nil {
		return recognizer.longAltPending
	}
	return recognizer.matchesMenuMaskChord(recognizer.chordMax, timeMS)
}

func (recognizer *hotkeyRecognizer) handlePartialAltRelease(altReleased bool, now modifierMask, timeMS float64) bool {
	maskMenu := altReleased && recognizer.shouldMaskPartialAltRelease(timeMS)
	if now&modifierOptionMask == 0 {
		recognizer.clearAltMaskState()
	}
	return maskMenu
}

type altMaskSnapshot struct {
	swallowedWithAlt  bool
	altUnswallowedKey bool
	longAltPending    bool
}

func (recognizer *hotkeyRecognizer) snapshotAltMask() altMaskSnapshot {
	if recognizer.pressed&modifierOptionMask == 0 {
		return altMaskSnapshot{}
	}
	return altMaskSnapshot{
		swallowedWithAlt:  recognizer.swallowedWithAlt,
		altUnswallowedKey: recognizer.altUnswallowedKey,
		longAltPending:    recognizer.longAltPending,
	}
}

func (recognizer *hotkeyRecognizer) restoreAltMask(snapshot altMaskSnapshot) {
	recognizer.swallowedWithAlt = snapshot.swallowedWithAlt
	recognizer.altUnswallowedKey = snapshot.altUnswallowedKey
	recognizer.longAltPending = snapshot.longAltPending
}

func (recognizer *hotkeyRecognizer) clearAltMaskState() {
	recognizer.swallowedWithAlt = false
	recognizer.altUnswallowedKey = false
	recognizer.longAltPending = false
}

func (recognizer *hotkeyRecognizer) recordAltKeyDown(swallow bool) {
	if recognizer.pressed&modifierOptionMask == 0 {
		return
	}
	if swallow {
		if !recognizer.altUnswallowedKey {
			recognizer.swallowedWithAlt = true
		}
		return
	}
	recognizer.altUnswallowedKey = true
	recognizer.swallowedWithAlt = false
}

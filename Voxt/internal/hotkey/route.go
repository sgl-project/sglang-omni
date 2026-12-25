package hotkey

import (
	"slices"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// Phase is where the session is, as routing sees it.
type Phase int

const (
	// Idle: no session, or one that ended (an answer card may show).
	Idle Phase = iota
	// Recording: the microphone is on.
	Recording
	// Busy: recognising, composing or delivering; only the cancel
	// shortcut acts.
	Busy
	// Composing: an answer card is still streaming; it can finish in the
	// background, so a feature's binding starts its session as in Idle.
	Composing
)

// Action is what a hotkey event does.
type Action int

const (
	None Action = iota
	// Start a session of Decision.Feature; Hold when a long press
	// started it (its release stops it).
	Start
	// Stop recording (the session goes on to recognition).
	Stop
	// Cancel the session.
	Cancel
	// Paste the last result.
	Paste
	// Switch the session to Decision.Feature: it goes on recording (or
	// recognising), and its text goes that feature's way.
	Switch
)

func (a Action) String() string {
	switch a {
	case Start:
		return "start"
	case Stop:
		return "stop"
	case Cancel:
		return "cancel"
	case Paste:
		return "paste"
	case Switch:
		return "switch"
	}
	return "none"
}

// Decision is Route's answer.
type Decision struct {
	Action  Action
	Feature string
	Hold    bool
}

// Route decides what a hotkey.event does (Voxt's rules, docs/
// HotkeyRules.zh-CN.md, simplified):
//
//   - Idle: a tap or double tap of a feature's binding starts it; a long
//     press starts it on "down" and its "up" stops it; PasteLast pastes;
//     Note starts a note (Decision.Feature Note); a session slot's tap
//     switches the slot (Decision.Feature session-N, also in Composing:
//     the streaming answer keeps its own slot).
//   - Recording: the binding of the session's feature now, or of the
//     feature it started with, stops it (the feature now runs), and so
//     does Transcribe's; another feature's (Translate, Rewrite) switches
//     the session to it, which goes on recording (sw names both features; its zero value
//     is a session whose feature stays, such as a note, a task or a try,
//     where any feature's binding only stops: the "common stop"). A tap fires at once while active; the "up" of the long press
//     that started the session stops it, other "up"s do nothing. Cancel
//     cancels. With Strict shortcuts on (strict is the session's feature),
//     only that feature's bindings stop; another feature's do nothing.
//     PasteLast stops only when its own chord is Return and Return
//     finishing is live (its Return may be the finish the plan dropped);
//     otherwise it waits.
//   - Busy: the cancel shortcut cancels; another feature's tap switches
//     the session while its speech is still recognised (the session says
//     whether it still can); everything else waits.
//   - Composing: an answer streams into its card; a feature's binding
//     starts its session as in Idle (the answer finishes in the
//     background), the cancel shortcut acts on the streaming session.
//
// holdBinding is the binding whose long press started the session ("":
// none); strict is the feature that started it with Strict shortcuts on
// ("": off); finish is whether the recording's plan has Return finishing
// (a Transcribe one, not a note, with the setting on). For PasteLast the
// caller also requires its own chord to be Return.
func Route(e proto.HotkeyEventParams, phase Phase, holdBinding, strict string, sw Switching, finish bool) Decision {
	if e.Binding == FinishID {
		if phase == Recording && e.Phase == proto.PhaseTrigger && finish {
			return Decision{Action: Stop}
		}
		return Decision{}
	}
	if e.Binding == proto.HotkeyCancel {
		if phase != Idle {
			return Decision{Action: Cancel}
		}
		return Decision{}
	}
	feature, _, ok := ParseID(e.Binding)
	if !ok {
		return Decision{}
	}
	if _, isSession := SessionSlot(feature); isSession {
		// A slot switches only with nothing recording or on its way:
		// idle, or an answer still streaming (it keeps its own slot
		// while finishing in the background, #4005).
		if (phase == Idle || phase == Composing) && e.Phase == proto.PhaseTrigger {
			return Decision{Action: Start, Feature: feature}
		}
		return Decision{}
	}
	if feature == PasteLast {
		if e.Phase != proto.PhaseTrigger {
			return Decision{}
		}
		switch phase {
		case Idle:
			return Decision{Action: Paste}
		case Recording:
			if finish {
				return Decision{Action: Stop} // its Return may be the finish the plan dropped
			}
		}
		return Decision{}
	}
	switch phase {
	case Idle, Composing:
		switch e.Phase {
		case proto.PhaseTrigger:
			return Decision{Action: Start, Feature: feature}
		case proto.PhaseDown:
			return Decision{Action: Start, Feature: feature, Hold: true}
		}
	case Recording:
		if strict != "" && feature != strict {
			return Decision{}
		}
		if sw.switches(feature, strict) {
			switch e.Phase {
			case proto.PhaseTrigger, proto.PhaseDown:
				return Decision{Action: Switch, Feature: feature}
			case proto.PhaseUp:
				if e.Binding == holdBinding {
					return Decision{Action: Stop}
				}
			}
			return Decision{}
		}
		switch e.Phase {
		case proto.PhaseTrigger, proto.PhaseDown:
			return Decision{Action: Stop}
		case proto.PhaseUp:
			if e.Binding == holdBinding {
				return Decision{Action: Stop}
			}
		}
	case Busy:
		if sw.switches(feature, strict) && e.Phase == proto.PhaseTrigger {
			return Decision{Action: Switch, Feature: feature}
		}
	}
	return Decision{}
}

// Switching is what a session that can switch its feature is: Current
// its feature now, Start the one it started with. The zero value: one
// that cannot switch.
type Switching struct{ Current, Start string }

// switches says whether feature's binding switches the session: one of
// the three voice features other than its current and its start one,
// with Strict shortcuts off. The start feature's binding stops instead,
// whatever the session became: the key that began it ends it. So does
// Transcribe's: the plain key ends any recording, and Tab goes back to
// Transcribe.
func (sw Switching) switches(feature, strict string) bool {
	return strict == "" && sw.Current != "" && feature != sw.Current && feature != sw.Start && feature != Transcribe &&
		slices.Contains(Features, feature) && slices.Contains(Features, sw.Current)
}

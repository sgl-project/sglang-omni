package main

import (
	"strconv"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/macx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

// A fresh prefix on each step resets the helper's pending taps. Even a late
// event from a closed test can never be dispatched as a normal shortcut.
const testPrefix = "test/"
const probeAdvance = 850 * time.Millisecond

type shortcutStep struct {
	key                  string
	unmatched            bool
	title, keys, problem string
	binding              proto.HotkeyBinding
	cancel, passed       bool
}

type shortcutProbe struct {
	steps                 []shortcutStep
	all, retest           bool
	index, turn           int
	path                  string
	ready, down, received bool
	observed, other, hint string
	lastFlags             uint64
	unwatch               func()
	diagnosis             *probeDiagnosis
}

func (p *shortcutProbe) prefix() string { return testPrefix + strconv.Itoa(p.turn) + "/" }
func (p *shortcutProbe) current() *shortcutStep {
	if p.index >= len(p.steps) {
		return nil
	}
	return &p.steps[p.index]
}

// Use the configured rows, in display order. A shortcut missing from the
// effective plan stays visible so that a conflict cannot silently pass.
func (a *app) probeSteps(id string) []shortcutStep {
	plan := a.hotkeyPlan()
	var steps []shortcutStep
	for _, row := range a.shortcutsSettingsModel().Rows {
		if id == retestID && !row.Key.LastTest.pending() {
			continue
		}
		if !row.HasShortcut || (id != "" && id != retestID && row.Key.ID != id) {
			continue
		}
		target := row.Key.ID
		s := shortcutStep{title: row.Title, keys: row.KeyText, key: row.resultKey(a.prefs.Features)}
		if len(row.Problems) > 0 {
			s.problem = row.Problems[0]
		}
		switch row.Feature {
		case hotkey.Note, hotkey.Task, hotkey.PasteLast:
			target = row.Feature
		case hotkey.CancelID:
			s.cancel = true
			if plan.Cancel != nil {
				s.binding = *plan.Cancel
			}
		case hotkey.SGLiveStop:
			// The stop key is normally only watched with the SGLive bar open.
			f := a.prefs.Features
			f.Cancel = f.SGLive.StopShortcut
			if cancel := hotkey.Build(f, nil).Cancel; cancel != nil {
				s.binding = *cancel
				s.cancel = true
			}
		}
		if !s.cancel {
			for _, b := range plan.Bindings {
				_, _, opens := hotkey.ParseSGLiveOpen(b.ID)
				if b.ID == target || (row.Feature == hotkey.SGLive && opens) {
					s.binding = b
					break
				}
			}
		}
		steps = append(steps, s)
	}
	return steps
}

func (a *app) testKeys(id string) {
	if a.hotkeyPhase() != hotkey.Idle || a.answer.open || a.bgID != "" || a.bar.view.Phase == sgliveOpen {
		a.toast(i18n.T("Finish the current session before testing a shortcut."))
		return
	}
	a.stopKeys()
	steps := a.probeSteps(id)
	if len(steps) == 0 {
		a.toast(i18n.T("Set a shortcut first."))
		return
	}
	a.keyRec.turn++
	p := &shortcutProbe{steps: steps, all: id == "" || id == retestID, retest: id == retestID, path: a.setRouter.Path()}
	a.keyRec.shown = true
	a.keyRec.probe = p
	a.keyRec.keyRecording = keyRecording{ID: testPrefix + id}
	if a.win != nil {
		p.unwatch = macx.WatchShortcutWindow(func(code int, flags uint64) {
			turn := p.turn
			a.post(func() {
				if a.keyRec.probe == p && p.turn == turn {
					p.observe(code, flags)
				}
			})
		})
	}
	a.beginProbeStep()
}

// Window events only explain what was pressed. A match always comes from
// Voxt's shortcut listener. Modifier releases must not erase a chord.
func (p *shortcutProbe) observe(code int, flags uint64) {
	previous := p.lastFlags
	p.lastFlags = flags
	if p.current() == nil || p.down || p.received || code < 0 && flags&^previous == 0 {
		return
	}
	if text := hotkey.ObservedChord(code, flags); text != "" {
		p.observed = chordLabel(text)
		p.other = ""
	}
}

func (a *app) beginProbeStep() {
	p := a.keyRec.probe
	p.turn++
	p.ready, p.down, p.received = false, false, false
	p.observed, p.hint, p.other = "", "", ""
	p.lastFlags = 0
	p.diagnosis = nil
	// A disconnected helper or an inactive binding can never be marked
	// successful by a local event.
	if !a.helperReady() || !a.hotkeys.Installed {
		p.hint = i18n.T("Shortcut listener unavailable. Check Permissions.")
	}
	a.syncHotkeys()
}

func (p *shortcutProbe) configure(params *proto.HotkeyConfigureParams) {
	prefix := p.prefix()
	for i := range params.Bindings {
		params.Bindings[i].ID = prefix + params.Bindings[i].ID
	}
	// Use the helper's normal cancellation priority only on the cancel step.
	// Keeping Active false elsewhere preserves double-tap recognition.
	if s := p.current(); s != nil && s.cancel && s.binding.ID != "" {
		b := s.binding
		b.ID = prefix + b.ID
		params.Cancel = &b
		params.Active = true
	}
}

func (a *app) probeReady() {
	p := a.keyRec.probe
	if p == nil || p.current() == nil || p.ready {
		return
	}
	p.ready = true
	s := p.current()
	if s.binding.ID == "" {
		p.hint = i18n.T("This shortcut is inactive. Check for conflicting bindings.")
		return
	}
	p.hint = ""
}

// Only a user request inspects other listeners. Pressing another key while
// this runs updates the diagnosis without leaving the current step.
type probeDiagnosis struct {
	listening, checking bool
	apps                string
}

func (a *app) troubleshootShortcut() {
	p := a.keyRec.probe
	if p == nil || p.current() == nil || p.received || p.diagnosis != nil {
		return
	}
	d := &probeDiagnosis{listening: a.helperReady() && a.hotkeys.Installed}
	p.diagnosis = d
	p.current().unmatched = true
	a.rememberShortcut(p.current(), probeUnmatched)
	b := p.current().binding
	if !d.listening || !p.ready || b.ID == "" || b.Button != nil || p.down || p.observed != "" {
		return
	}
	d.checking = true
	a.async(func() {
		apps := macx.ShortcutListeners(b.Key == nil)
		a.post(func() {
			if a.keyRec.probe != p || p.diagnosis != d {
				return
			}
			d.checking = false
			d.apps = strings.Join(apps, ", ")
		})
	})
}

func (a *app) advanceProbe() {
	p := a.keyRec.probe
	if p == nil || !p.all || p.current() == nil {
		return
	}
	s := p.current()
	if !s.passed {
		s.unmatched = s.unmatched || p.observed != ""
		if s.unmatched {
			a.rememberShortcut(s, probeUnmatched)
		} else {
			a.rememberShortcut(s, probeSkipped)
		}
	}
	p.index++
	a.beginProbeStep()
}

func (a *app) retryProbe() {
	p := a.keyRec.probe
	if p != nil && p.diagnosis != nil && p.current() != nil && !p.received {
		a.beginProbeStep()
		return
	}
	if p == nil || (p.current() != nil && (p.all || !p.received)) {
		return
	}
	p.index = 0
	for i := range p.steps {
		p.steps[i].passed = false
		p.steps[i].unmatched = false
	}
	a.beginProbeStep()
}

func (a *app) otherShortcut(id string) string {
	f, i, ok := hotkey.ParseID(id)
	if _, _, open := hotkey.ParseSGLiveOpen(id); open {
		f, i, ok = hotkey.SGLive, 0, true
	}
	if ok {
		keys := hotkey.HotkeysOf(a.prefs.Features, f)
		if i >= 0 && i < len(keys) {
			return chordLabel(keys[i].Keys)
		}
	}
	return ""
}

// Consume all actions, including unrelated bindings and late arrivals.
func (a *app) probeEvent(e proto.HotkeyEventParams) bool {
	p := a.keyRec.probe
	if p == nil {
		return strings.HasPrefix(e.Binding, testPrefix)
	}
	s := p.current()
	if s == nil || p.received || e.Generation != a.hotkeyGen {
		return true
	}
	id, ok := strings.CutPrefix(e.Binding, p.prefix())
	if !ok {
		return true
	}
	if id != s.binding.ID || e.Behavior != s.binding.Behavior {
		if !p.down {
			if name := a.otherShortcut(id); name != "" {
				p.observed = name
				p.other = probeTrigger(e.Behavior)
			}
		}
		return true
	}
	if e.Behavior == proto.BehaviorLongPress {
		if e.Phase == proto.PhaseDown {
			p.down = true
			p.observed = s.keys
			p.other = ""
			return true
		}
		if !p.down || e.Phase != proto.PhaseUp {
			return true
		}
		p.down = false
	} else if e.Phase != proto.PhaseTrigger {
		return true
	}
	p.received, s.passed, s.unmatched = true, true, false
	a.rememberShortcut(s, probePassed)
	p.diagnosis = nil
	p.hint, p.other, p.observed = "", "", s.keys
	if p.all {
		turn := p.turn
		a.later(probeAdvance, func() {
			if a.keyRec.probe == p && p.turn == turn {
				a.advanceProbe()
			}
		})
	}
	return true
}

func probeTrigger(behavior string) string {
	trigger := settings.TriggerTap
	if behavior == proto.BehaviorDoubleTap {
		trigger = settings.TriggerDouble
	}
	if behavior == proto.BehaviorLongPress {
		trigger = settings.TriggerLong
	}
	return uitext.TriggerTextFor(i18n.CurrentTranslator(), trigger)
}

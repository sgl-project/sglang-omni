package main

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

type shortcutProbeRow struct {
	Title, Keys       string
	Passed, Unmatched bool
}

type shortcutProbeView struct {
	Title, Progress, Feature, Instruction, Keys string
	Observed, Status, Hint                      string
	CheckTitle, Advice                          string
	All, Down, Passed, Finished                 bool
	Index, Count, Pending                       int
	Results                                     []shortcutProbeRow
}

func (p *shortcutProbe) viewState() shortcutProbeView {
	v := shortcutProbeView{All: p.all, Index: p.index, Count: len(p.steps), Title: i18n.T("Test shortcut"),
		Observed: p.observed, Hint: p.hint, Down: p.down, Passed: p.received}
	s := p.current()
	if s == nil {
		v.Finished = true
		passed := 0
		for _, step := range p.steps {
			if step.passed {
				passed++
			}
			v.Results = append(v.Results, shortcutProbeRow{step.title, step.keys, step.passed, step.unmatched})
		}
		v.Pending = len(p.steps) - passed
		v.Title = i18n.T("Shortcut test results")
		v.Progress = i18n.T("%d of %d shortcuts matched", passed, len(p.steps))
		return v
	}
	if p.all {
		v.Title = i18n.T("Test all shortcuts")
		if p.retest {
			v.Title = i18n.T("Retest pending shortcuts")
		}
		v.Progress = i18n.T("Step %d of %d", p.index+1, len(p.steps))
	}
	v.Feature = s.title
	v.Keys = s.keys
	if p.diagnosis != nil && !p.received {
		v.Hint = ""
		v.CheckTitle, v.Advice = p.diagnose(s)
	}
	switch s.binding.Behavior {
	case proto.BehaviorLongPress:
		v.Instruction = i18n.T("Hold, then release")
	case proto.BehaviorDoubleTap:
		v.Instruction = i18n.T("Tap twice")
	default:
		v.Instruction = i18n.T("Tap once")
	}
	switch {
	case p.received:
		v.Status = i18n.T("Shortcut received")
	case p.down:
		v.Status = i18n.T("Release the keys")
	case p.other != "":
		v.Status = i18n.T("Different shortcut")
		v.Observed = p.other + " · " + p.observed
	case p.observed != "":
		v.Status = i18n.T("Key received, waiting for a match")
	case !p.ready && p.hint == "":
		v.Status = i18n.T("Preparing shortcut test…")
	default:
		v.Status = i18n.T("No shortcut received yet")
	}
	return v
}

// Keep the distinction between a local key event and a helper match.
// macOS cannot identify the application that intercepted a particular key.
func (p *shortcutProbe) diagnose(s *shortcutStep) (string, string) {
	d := p.diagnosis
	switch {
	case !d.listening || !p.ready:
		return i18n.T("Shortcut listener not ready"), i18n.T("Check Accessibility in Settings → Permissions, then return here and try again.")
	case s.binding.ID == "":
		return i18n.T("Shortcut not active"), i18n.T("Check whether another Voxt action uses the same shortcut. Change one of them and retest.")
	case p.down:
		return i18n.T("Press detected, waiting for release"), i18n.T("Release all keys. If this message remains, retry this step and hold the shortcut again.")
	case p.other != "":
		return i18n.T("Another shortcut matched"), i18n.T("Voxt matched %s. Try %s instead. Check the side of each modifier and how you press it.", p.other+" · "+p.observed, s.keys)
	case p.observed != "":
		title := i18n.T("The window received a key, but Voxt did not match it")
		switch s.binding.Behavior {
		case proto.BehaviorDoubleTap:
			return title, i18n.T("Release all keys, then tap %s twice in quick succession.", s.keys)
		case proto.BehaviorLongPress:
			return title, i18n.T("Hold %s until the prompt changes, then release it.", s.keys)
		default:
			return title, i18n.T("Tap %s once and release it. Check left and right modifiers and avoid extra keys.", s.keys)
		}
	case s.binding.Button != nil:
		return i18n.T("No mouse button detected"), i18n.T("Check your mouse software for button remapping, then try the shortcut again.")
	case s.problem != "":
		return i18n.T("Check the shortcut settings"), s.problem
	case d.checking:
		return i18n.T("Checking other listeners…"), ""
	case d.apps != "":
		return i18n.T("Listening, but no key reached Voxt"), i18n.T("%s also monitors these types of keys. Try quitting the app completely, then retest. Switching input sources may leave it running.", d.apps)
	default:
		return i18n.T("Listening, but no key reached Voxt"), i18n.T("Keep this window in front and press %s. If nothing appears, check keyboard remapping and other apps’ shortcuts.", s.keys)
	}
}

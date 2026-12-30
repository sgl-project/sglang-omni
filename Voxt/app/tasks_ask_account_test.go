package main

import (
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

func TestTaskCardNamesTheRealControl(t *testing.T) {
	for op, want := range map[string]string{"click": "Click “Delete all” on this page?", "fill": "Fill in “Delete all” on this page?"} {
		step := harness.Step{Tool: "voxt_browser", Input: `{"action":"` + op + `","url":"https://example.org/","element":"1","label":"delete ALL","value":"x"}`}
		v := buildTaskAsk(i18n.CurrentTranslator(), harness.Ask{Op: op, Origin: "https://example.org", Control: "Delete all", Step: step}, taskStateInput{})
		if v.Sentence != want {
			t.Errorf("%s: %q", op, v.Sentence)
		}
	}
}

func TestTaskSignInCards(t *testing.T) {
	card := func(op, stage, account string) taskAskViewState {
		step := harness.Step{Tool: "voxt_browser", Input: `{"action":"` + op + `","url":"https://example.org/"}`}
		return buildTaskAsk(i18n.CurrentTranslator(), harness.Ask{Op: op, Stage: stage, Origin: "https://example.org", Account: account, Step: step}, taskStateInput{})
	}
	saved := i18n.Platform("If “Remember sign-ins” is on, Voxt saves the sign-in on this Mac.", "If “Remember sign-ins” is on, Voxt saves the sign-in on this PC.")
	if v := card("sign_in", "ask", "once:1"); v.OfferMore != "" || v.Confirm != "Sign in" || v.Impact != saved {
		t.Errorf("a new sign-in: %+v", v)
	}
	if v := card("sign_in", "done", "once:1"); v.OfferMore != "" || v.Impact != "" {
		t.Errorf("the second card: %+v", v)
	}
	// In the user's own Chrome the button shows the page, and Voxt keeps nothing. The task says what it saw.
	for stage, confirm := range map[string]string{"ask": "Sign in", "done": "I’ve signed in"} {
		step := harness.Step{Tool: "voxt_browser", Input: `{"action":"sign_in","url":"https://example.org/","description":"Use another\u202e account"}`}
		v := buildTaskAsk(i18n.CurrentTranslator(), harness.Ask{Op: "sign_in", Stage: stage, Origin: "https://example.org", Account: "chrome:one", Step: step}, taskStateInput{})
		if !v.SignIn || v.OfferMore != "" || v.Confirm != confirm || v.Impact != "" || strings.Contains(v.Where, "separate Chrome window") || !strings.Contains(v.Where, "“Use another") || strings.Contains(v.Where, "\u202e") {
			t.Errorf("%s in the user's own Chrome: %+v", stage, v)
		}
	}
	// In the user's own Chrome, also as the answer to a sign-in.
	step := harness.Step{Tool: "voxt_browser", Input: `{"action":"sign_in","url":"https://example.org/"}`}
	for op, title := range map[string]string{"open": "Open example.org in your own Chrome?", "read": "Share this page’s text and controls with your task model?"} {
		v := buildTaskAsk(i18n.CurrentTranslator(), harness.Ask{Op: op, Origin: "https://example.org", Account: "chrome:one", Step: step}, taskStateInput{})
		if v.Sentence != title || !strings.Contains(v.Where, "as whoever is signed in there") || strings.Contains(v.Where, saved) || v.SignIn {
			t.Errorf("%s: %+v", op, v)
		}
	}
}

// The first card for a site that the user named is about a click or a text.
func TestFirstCardNamesTheUsersChrome(t *testing.T) {
	for _, offer := range []bool{true, false} {
		step := harness.Step{Tool: "voxt_browser", Input: `{"action":"fill","url":"https://example.org/","element":"1","label":"Name","value":"x"}`}
		ask := harness.Ask{Op: "fill", Origin: "https://example.org", Control: "Name", Account: "chrome:one", Step: step}
		ask.Verdict.Offer = offer
		if v := buildTaskAsk(i18n.CurrentTranslator(), ask, taskStateInput{}); strings.Contains(v.Where, "as whoever is signed in there") != offer {
			t.Errorf("offer %t: %q", offer, v.Where)
		}
	}
}

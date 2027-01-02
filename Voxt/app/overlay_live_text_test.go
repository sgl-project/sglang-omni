package main

import (
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

// TestLiveTextOnlyGoesOn: the full stop that a speech model puts after each
// unfinished phrase is not shown, so that the next words only add to the
// live text; the bar keeps it as it was once the recording stops.
func TestLiveTextOnlyGoesOn(t *testing.T) {
	a, _, _ := newTestApp(t)
	shown := ""
	for _, partial := range []string{"入口不。", "入口不太好找。", "入口不太好找。It costs 3.", "入口不太好找。It costs 3.5 dollars, "} {
		a.sess = session.Snapshot{ID: "s1", State: session.Recording, Partial: partial}
		a.overlaySync()
		got := a.ov.projection.view.Pill.LiveText
		if got == "" || !strings.HasPrefix(got, shown) {
			t.Errorf("%q after %q takes words back", got, shown)
		}
		shown = got
	}
	if want := "入口不太好找。It costs 3.5 dollars"; shown != want {
		t.Errorf("the live text is %q, want %q", shown, want)
	}
	a.sess = session.Snapshot{ID: "s1", State: session.Recognizing, Partial: "入口不太好找。It costs 3.5 dollars."}
	a.overlaySync()
	if got := a.ov.projection.view.Pill.LockedText; got != shown {
		t.Errorf("after the stop %q, was %q", got, shown)
	}
	if got := pillSessionFor(session.Snapshot{ID: "s1", State: session.Recording}, false, "s1", "Muted.").Partial; got != "Muted." {
		t.Errorf("a note shows as %q", got)
	}
}

// TestLiveTextOfOtherScripts: nor is the mark that ends a phrase in a script
// with marks of its own.
func TestLiveTextOfOtherScripts(t *testing.T) {
	for _, partial := range []string{"मुझे लगता है।", "ॐ शान्तिः॥", "مجھے لگتا ہے۔", "هل أنت هنا؟", "أنا هنا،", "أنا هنا؛", "ကောင်းတယ်။", "ဟုတ်ကဲ့၊", "ល្អ។", "អរគុណ៕", "ሰላም ነው።", "ደህና፧", "ሰላም፣", "Լավ է։"} {
		_, mark := utf8.DecodeLastRuneInString(partial)
		want := partial[:len(partial)-mark]
		if got := pillSessionFor(session.Snapshot{State: session.Recording, Partial: partial}, false, "", "").Partial; got != want {
			t.Errorf("%q shows as %q, want %q", partial, got, want)
		}
	}
}

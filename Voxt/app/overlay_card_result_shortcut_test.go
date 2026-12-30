package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestNarrowReplaceResultKeepsFooterInsideCard reproduces the selected-text
// Translate result: Replace also draws a Return key cap, which the preview
// must reserve along with the label and the other footer buttons.
func TestNarrowReplaceResultKeepsFooterInsideCard(t *testing.T) {
	for _, lang := range []string{"en", "zh-Hans"} {
		t.Run(lang, func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.updateSettings(func(s *settings.Settings) {
				s.Features.CardFrames = map[string]settings.CardFrame{recordingSizeKey: {W: layout.LinesMinW}}
			})
			setGeometryLanguage(lang)(t, a)

			snapshot := session.Snapshot{
				ID: "narrow-replace", Kind: store.KindTranslate, State: session.Recording,
				Partial: "A short transcript.", Replace: true, TargetLanguage: "zh-Hant",
			}
			snap(a, snapshot)
			snapshot.State = session.Done
			snapshot.Card = true
			snapshot.Result = "A result."
			snapshot.Delivery = deliver.ReasonReplace
			snap(a, snapshot)

			renderOverlay(t, a)
			a.overlayRestyle()
			tt := hudTester(a.overlayView, a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
			frames(tt)
			right := float32(layout.Pad + a.ov.w - layout.CardPadX)
			for _, label := range []string{"Replace", "Translate into", "Copy", "Ask about this", "More"} {
				r, ok := tt.Find(i18n.T(label))
				if !ok {
					t.Errorf("no %q control in %q", i18n.T(label), firstTexts(tt))
					continue
				}
				t.Logf("%q control at %+v; content right edge %v", label, r, right)
				if r.X+r.W > right+0.5 {
					t.Errorf("%q at %+v crosses the card content edge %v", label, r, right)
				}
			}
			if close, ok := tt.Find(i18n.T("Close")); !ok {
				t.Error("no Close control")
			} else if close.X+close.W > float32(layout.Pad+a.ov.w-6)+0.5 {
				t.Errorf("Close at %+v crosses the card border", close)
			}
		})
	}
}

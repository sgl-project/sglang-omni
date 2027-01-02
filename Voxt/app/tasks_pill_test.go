package main

import (
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestVocodePillAndShortcut(t *testing.T) {
	for locale, focus := range map[string]string{"en": "draft editor focused", "zh-Hans": "编辑框获得焦点"} {
		tr := i18n.NewTranslator(locale)
		input := sessionOverlayProjectionInput{Mode: ovRecording, Snapshot: session.Snapshot{Task: true, State: session.Recording, Switchable: true}}
		pill := buildSessionPillViewState(tr, input, time.Now())
		if pill.Title != "Vocode" || pill.Kind != "task" || pill.CanSwitch || !pillCentered(pill.Kind) || !sessionTopHighlight(pill.Kind) {
			t.Fatalf("%s: unexpected task pill %+v", locale, pill)
		}
		pill.LiveText = "words"
		state := sessionOverlayViewState{Mode: ovRecording, Pill: pill}
		found := false
		for _, text := range sessionOverlayTexts(&state, sessionOverlayLayout{}) {
			if text == glowText(pill.WorkingLabel) {
				found = true
			}
		}
		if !found {
			t.Error("compact Vocode preview omitted working label measurement")
		}
		binding := settings.Hotkey{Keys: "Control+Option+C", Trigger: settings.TriggerTap}
		row := buildSettingsShortcutRow(tr, hotkey.Task, 0, &binding, nil, keyRecording{})
		if !strings.Contains(row.Hint, focus) {
			t.Errorf("%s: missing focus condition: %q", locale, row.Hint)
		}
	}
}

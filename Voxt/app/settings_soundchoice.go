package main

// Settings → Microphone and sound → Sound: the built-in pairs of a start and
// a stop sound (Voxt's own cues and the family's sounds, settings_sounds.go).
// macOS's system sounds, chosen in the settings file, and a choice that is no
// pair show as their own.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

// soundPlayButton plays the pair, or stops it while it plays.
func soundPlayButton(c *ui.Context, pair settingsSoundPairViewState, actions settingsSoundsActions) {
	t := c.Theme()
	k := tok(t)
	if pair.Playing {
		c.After(pair.Remaining) // redraw when it ends
	}
	b := ghostBase(c.Key("audio-sound-play")).Size(px(t, 26), px(t, 26)).Center().Shrink(0).Label(pair.PlayLabel).Tooltip(pair.PlayLabel).Selected(pair.Playing)
	col := k.Text2
	switch {
	case pair.Playing:
		b.Background(k.AccentSoft)
		col = k.AccentInk
	case b.Hovered():
		col = k.Text
	}
	b.Children(func() {
		ui.Icon(c, icons.TurntableMusicNoteLineDuotone.Linear).Size(px(t, 15), px(t, 15)).TextColor(col)
	})
	if b.Clicked() {
		if pair.Playing {
			actions.stopPreview()
		} else {
			actions.previewSoundPair(pair.Start, pair.Stop)
		}
	}
}

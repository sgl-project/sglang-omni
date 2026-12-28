package main

// The sounds of a recording, Settings → Audio → Sound (settings_audio.go;
// its controls are settings_soundchoice.go's): which sound plays when a
// recording starts and when it stops (Voxt's own cues, internal/cues, in
// every build; the ActNow family's sounds, actnowkit's sounds package,
// shipped in resources/sounds; a macOS system sound; none), their volume,
// and trying them. A preview cuts the one before it short; Try shows the
// accent while it is heard. The cues of a recording are recordingAudio's
// (mute_link.go). A family sound a build lacks (one without
// resources/sounds) plays as Pop or Tink.

import (
	"math"
	"slices"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

func soundsRow(c *ui.Context, state settingsSoundsViewState, actions settingsSoundsActions) {
	t := c.Theme()
	on := state.SourceID != soundNoneID
	title := i18n.T("Start and stop sounds")
	settingRow(c, "audio-sounds", title, "", func() {
		if toggle(c.Key("audio-sounds-on"), &on).Label(title).Changed() {
			source := soundNoneID
			if on {
				source = state.SourceValues[0]
			}
			actions.chooseSoundSource(source)
		}
	})
	if !on {
		return
	}
	system := i18n.Platform("macOS sounds", "Windows sounds")
	labels, selected := []string{}, system
	var chosen *settingsSoundPairViewState
	for i := range state.Pairs {
		pair := &state.Pairs[i]
		labels = append(labels, pair.Name)
		if pair.Chosen && state.SourceID == soundBuiltInID {
			selected, chosen = pair.Name, pair
		}
	}
	if state.SourceID == soundSystemID { // the settings file's own
		labels = append(labels, system)
	}
	note := ""
	if chosen != nil {
		note = chosen.Sounds
	}
	settingRowNote(c, "audio-sound", i18n.T("Sound"), note, func() {
		if chosen != nil {
			soundPlayButton(c, *chosen, actions)
		}
		if ui.Select(c.Key("audio-sound-select"), &selected, labels).Label(i18n.T("Sound")).Width(px(t, 176)).Shrink(1).MinWidth(px(t, 120)).Changed() {
			if index := slices.Index(labels, selected); index < len(state.Pairs) {
				actions.chooseSoundPair(state.Pairs[index].Start, state.Pairs[index].Stop)
			}
		}
	})
	soundVolumeRow(c, state, actions)
}

// soundVolumeRow is Volume; a volume of the settings file's own shows as the nearest.
func soundVolumeRow(c *ui.Context, state settingsSoundsViewState, actions settingsSoundsActions) {
	title := i18n.T("Volume")
	settingRow(c, "audio-volume", title, "", func() {
		choice := 0
		for i, volume := range soundVolumes {
			if math.Abs(float64(volume-state.Volume)) < math.Abs(float64(soundVolumes[choice]-state.Volume)) {
				choice = i
			}
		}
		if segmented(c.Key("audio-volume-seg"), &choice, i18n.X("volume", "Quiet"), i18n.X("volume", "Medium"), i18n.X("volume", "Loud")).Label(title).Changed() {
			actions.setSoundVolume(soundVolumes[choice])
		}
	})
}

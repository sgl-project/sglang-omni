package main

import (
	"errors"
	"fmt"
	"sync"

	"github.com/hehehai/actnowkit/sounds"
	"github.com/sgl-project/sglang-omni/Voxt/internal/winsound"
)

// errNoSystemSound: Windows has no sounds by the Mac's names ("Pop").
var errNoSystemSound = errors.New("sounds: no system sound of that name on Windows")

// pcmOutput plays the catalogue's WAV files on winsound, decoded once at
// Load: actnowkit's own output plays nothing off macOS.
type pcmOutput struct {
	mu   sync.Mutex
	pcm  map[string]sounds.PCM
	play func(left, right []float32, rate int, volume float64) (*winsound.Voice, error)
}

func newPCMOutput() *pcmOutput {
	return &pcmOutput{pcm: map[string]sounds.PCM{}, play: winsound.Play}
}

func (o *pcmOutput) Load(key string, data []byte) error {
	o.mu.Lock()
	defer o.mu.Unlock()
	if _, ok := o.pcm[key]; ok {
		return nil
	}
	pcm, ok := sounds.DecodeWAV(data)
	if !ok {
		return fmt.Errorf("sounds: %s is not a WAV file", key)
	}
	o.pcm[key] = pcm
	return nil
}

func (o *pcmOutput) Play(key string, volume float64) (sounds.Voice, error) {
	o.mu.Lock()
	pcm, ok := o.pcm[key]
	o.mu.Unlock()
	if !ok {
		return nil, fmt.Errorf("sounds: %s is not loaded", key)
	}
	v, err := o.play(pcm.Left, pcm.Right, pcm.Rate, volume)
	if err != nil {
		return nil, fmt.Errorf("sounds: %s: %w", key, err)
	}
	return v, nil
}

func (o *pcmOutput) PlaySystem(name string, _ float64) (sounds.Voice, error) {
	return nil, fmt.Errorf("%w: %s", errNoSystemSound, name)
}

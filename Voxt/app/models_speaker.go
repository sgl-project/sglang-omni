package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"runtime"

	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni"
	"github.com/sgl-project/sglang-omni/Voxt/internal/resident"
	"github.com/sgl-project/sglang-omni/Voxt/internal/speaker"
	"github.com/sgl-project/sglang-omni/Voxt/internal/speakerrt"
)

type meetingSpeakerModel struct{ services local.Services }

func (m meetingSpeakerModel) Open(ctx context.Context) (speaker.Stream, error) {
	return local.OpenSpeakers(ctx, m.services)
}

// openSpeaker opens this platform's live speaker model: Sortformer on
// the native runtime on Windows, else the Core ML program.
func (a *app) openSpeaker(ctx context.Context, dir string) (speaker.Stream, error) {
	if models.LiveSpeakerModel(runtime.GOOS) == models.SpeakerSortformer {
		return a.openOmniSpeaker(ctx, dir)
	}
	exe, err := os.Executable()
	if err != nil {
		return nil, err
	}
	binary := filepath.Clean(filepath.Join(filepath.Dir(exe), "..", "Resources", "speaker", "voxtnew-speaker"))
	model := speakerrt.Model{Binary: binary, Dir: dir, Memory: procMemory, MaxMemory: 768 << 20}
	if rt := a.famRuntime(); rt != nil {
		// Reserve measured CPU inference memory with headroom, not the
		// much smaller download size. The process has a separate hard budget.
		rt.Reserve(ctx, models.SpeakerDiarization, 512<<20)
	}
	if events := a.modelEvents("speaker"); events != nil {
		model.OnReady = func(pid int) { events(resident.Event{Kind: resident.Loaded, ID: models.SpeakerDiarization, PID: pid}) }
		model.OnClose = func() { events(resident.Event{Kind: resident.Unloaded, ID: models.SpeakerDiarization}) }
	}
	return model.Open(ctx)
}

// warmOmniSpeaker compiles Sortformer's kernels once its download ends: on
// a new runtime build they take half a minute, which the first meeting's
// labels would otherwise wait for (omni.Speakers Warm).
func (a *app) warmOmniSpeaker() {
	dir := a.models.Dir(models.SpeakerSortformer)
	a.async(func() {
		m, err := a.omniSpeakers(dir)
		if err == nil {
			ctx, cancel := context.WithTimeout(context.Background(), omni.DefaultStartTimeout)
			err = m.Warm(ctx)
			cancel()
		}
		if err != nil {
			a.omniLog("warning", "warming "+models.SpeakerSortformer+": "+err.Error())
		}
	})
}

// openOmniSpeaker is Sortformer on the omni runtime: its server is the
// runtime's (started, idled and reported as the speech models'), and the
// stream holds it while the meeting labels speakers.
func (a *app) openOmniSpeaker(ctx context.Context, dir string) (speaker.Stream, error) {
	m, err := a.omniSpeakers(dir)
	if err != nil {
		return nil, err
	}
	return m.Open(ctx)
}

// omniSpeakers is Sortformer in dir on the omni runtime, unless Voxt quits.
func (a *app) omniSpeakers(dir string) (*omni.Speakers, error) {
	a.omniMu.Lock()
	if a.omniEnd {
		a.omniMu.Unlock()
		return nil, fmt.Errorf("%w: quitting", local.ErrNoRuntime)
	}
	rt, err := a.omniRuntime()
	a.omniMu.Unlock()
	if err != nil {
		return nil, err
	}
	return omni.NewSpeakers(rt, dir)
}

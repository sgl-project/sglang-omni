package main

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/voiceprint"
)

const voiceprintModelFile = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"

type voiceprintState struct {
	vpMu      sync.Mutex
	vpClient  *voiceprint.Client
	vpProfile *voiceprint.Profile
	vpBusy    bool
	vpStatus  string
	vpError   string
	vpSeq     uint64
}

func (a *app) openVoiceprint() {
	if a.lib == nil || a.lib.store == nil {
		return
	}
	p, ok, err := voiceprint.LoadProfile(context.Background(), a.lib.store.Documents())
	if err == nil && ok {
		a.vpMu.Lock()
		a.vpProfile = &p
		a.vpMu.Unlock()
	}
}

func (a *app) closeVoiceprint() {
	a.vpMu.Lock()
	client := a.vpClient
	a.vpClient = nil
	a.vpMu.Unlock()
	if client != nil {
		_ = client.Close()
	}
}

func (a *app) voiceprintClient() (*voiceprint.Client, error) {
	bin, err := omniLocate()
	if err != nil {
		return nil, fmt.Errorf("speech runtime not found: %w", err)
	}
	encBin := filepath.Join(filepath.Dir(bin), "voiceprint_encoder")
	if a.models == nil || !a.models.Installed(models.AuxVoiceprintCAMPP) {
		return nil, errors.New("CAM++ voiceprint model is not installed yet")
	}
	modelPath := filepath.Join(a.models.Dir(models.AuxVoiceprintCAMPP), voiceprintModelFile)

	a.vpMu.Lock()
	defer a.vpMu.Unlock()
	if a.vpClient == nil {
		a.vpClient = voiceprint.NewClient(encBin, modelPath)
	} else {
		a.vpClient.SetPaths(encBin, modelPath)
	}
	return a.vpClient, nil
}

type appVoiceprintVerifier struct {
	a *app
}

func (a *app) voiceprintVerifier() session.VoiceprintVerifier {
	return appVoiceprintVerifier{a: a}
}

func (v appVoiceprintVerifier) Verify(ctx context.Context, pcm []byte) (bool, float64, error) {
	a := v.a
	a.vpMu.Lock()
	var profile voiceprint.Profile
	hasProfile := a.vpProfile != nil && a.vpProfile.Valid()
	if hasProfile {
		profile = *a.vpProfile
	}
	a.vpMu.Unlock()
	if !hasProfile {
		return false, 0, voiceprint.ErrNotEnrolled
	}
	client, err := a.voiceprintClient()
	if err != nil {
		return false, 0, err
	}
	threshold := voiceprint.ClampThreshold(a.settings.Get().Audio.Voiceprint.Threshold)
	res, err := voiceprint.VerifyPCM(ctx, client, profile, pcm, threshold)
	if err != nil {
		return false, 0, err
	}
	return res.Matched, res.Score, nil
}

func (v appVoiceprintVerifier) FilterOwner(ctx context.Context, pcm []byte) (session.VoiceprintOutcome, error) {
	a := v.a
	a.vpMu.Lock()
	var profile voiceprint.Profile
	hasProfile := a.vpProfile != nil && a.vpProfile.Valid()
	if hasProfile {
		profile = *a.vpProfile
	}
	a.vpMu.Unlock()
	if !hasProfile {
		return session.VoiceprintOutcome{}, voiceprint.ErrNotEnrolled
	}
	client, err := a.voiceprintClient()
	if err != nil {
		return session.VoiceprintOutcome{}, err
	}
	threshold := voiceprint.ClampThreshold(a.settings.Get().Audio.Voiceprint.Threshold)
	res, err := voiceprint.FilterOwnerPCM(ctx, client, profile, pcm, threshold)
	if err != nil {
		return session.VoiceprintOutcome{}, err
	}
	return session.VoiceprintOutcome{
		Matched:         res.Matched,
		Filtered:        res.Filtered,
		PCM:             res.PCM,
		Score:           res.Score,
		BestScore:       res.BestScore,
		MinScore:        res.MinScore,
		KeptSegments:    res.KeptSegments,
		DroppedSegments: res.DroppedSegments,
		KeptDuration:    res.KeptDuration,
		DroppedDuration: res.DroppedDuration,
	}, nil
}

func (a *app) voiceprintSampleCount() int {
	a.vpMu.Lock()
	defer a.vpMu.Unlock()
	if a.vpProfile == nil {
		return 0
	}
	return a.vpProfile.SampleCount()
}

func (a *app) setVoiceprintEnabled(on bool) {
	if on && a.voiceprintSampleCount() == 0 {
		a.vpError = i18n.T("Record at least one voice sample first.")
		a.vpSeq++
		return
	}
	a.vpError = ""
	a.updateSettings(func(s *settings.Settings) {
		s.Audio.Voiceprint.Enabled = on
	})
	a.vpSeq++
}

func (a *app) setVoiceprintThreshold(threshold float64) {
	a.updateSettings(func(s *settings.Settings) {
		s.Audio.Voiceprint.Threshold = voiceprint.ClampThreshold(threshold)
	})
	a.vpSeq++
}

func (a *app) clearVoiceprint() {
	if a.lib != nil && a.lib.store != nil {
		_ = voiceprint.DeleteProfile(context.Background(), a.lib.store.Documents())
	}
	a.vpMu.Lock()
	a.vpProfile = nil
	a.vpMu.Unlock()
	a.vpStatus = ""
	a.vpError = ""
	a.vpSeq++
	a.updateSettings(func(s *settings.Settings) {
		s.Audio.Voiceprint.Enabled = false
	})
}

func (a *app) enrollVoiceprintSample() {
	a.runVoiceprintCapture(false)
}

func (a *app) testVoiceprint() {
	if a.voiceprintSampleCount() == 0 {
		a.vpError = i18n.T("Record at least one voice sample first.")
		a.vpSeq++
		return
	}
	a.runVoiceprintCapture(true)
}

func (a *app) runVoiceprintCapture(testOnly bool) {
	if a.vpBusy || !a.helperReady() {
		return
	}
	a.vpBusy = true
	a.vpError = ""
	if testOnly {
		a.vpStatus = i18n.T("Speak for 4 seconds to test voiceprint…")
	} else {
		a.vpStatus = i18n.T("Preparing CAM++ model and recording 4 seconds…")
	}
	a.vpSeq++

	devices := append([]string(nil), a.prefs.Audio.Devices...)
	threshold := voiceprint.ClampThreshold(a.prefs.Audio.Voiceprint.Threshold)
	audio := a.mic().Listener()

	a.async(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
		defer cancel()

		if a.models != nil && !a.models.Installed(models.AuxVoiceprintCAMPP) {
			if err := a.models.Download(models.AuxVoiceprintCAMPP); err != nil {
				a.finishVoiceprintOp("", fmt.Sprintf("download CAM++ model failed: %v", err))
				return
			}
			for {
				st := a.models.Status(models.AuxVoiceprintCAMPP)
				if st.Installed {
					break
				}
				if !st.Downloading {
					if st.Err != nil {
						a.finishVoiceprintOp("", fmt.Sprintf("download CAM++ model failed: %v", st.Err))
					} else {
						a.finishVoiceprintOp("", "CAM++ voiceprint model download did not finish")
					}
					return
				}
				select {
				case <-ctx.Done():
					a.finishVoiceprintOp("", fmt.Sprintf("download CAM++ model timed out: %v", ctx.Err()))
					return
				case <-time.After(150 * time.Millisecond):
				}
			}
		}

		client, err := a.voiceprintClient()
		if err != nil {
			a.finishVoiceprintOp("", err.Error())
			return
		}

		a.post(func() {
			if testOnly {
				a.vpStatus = i18n.T("Listening (4 seconds)…")
			} else {
				a.vpStatus = i18n.T("Recording your voice sample (4 seconds)…")
			}
			a.vpSeq++
		})

		var pcm []byte
		var pcmMu sync.Mutex
		jobID := "vp-" + core.NewID(time.Now())
		params := proto.CaptureParams{
			Devices:    devices,
			SampleRate: voiceprint.SampleRate,
			MaxSeconds: 4.0,
		}
		_, err = audio.Record(ctx, jobID, params, func(ev session.AudioEvent) {
			if ev.PCM != nil && len(ev.PCM.Data) > 0 {
				pcmMu.Lock()
				pcm = append(pcm, ev.PCM.Data...)
				pcmMu.Unlock()
			}
		})
		if err != nil {
			a.finishVoiceprintOp("", fmt.Sprintf("recording failed: %v", err))
			return
		}

		speech, dur := voiceprint.PrepareSpeech(pcm)
		if dur < voiceprint.MinSpeechDuration {
			a.finishVoiceprintOp("", i18n.T("Too little speech detected. Please speak normally for 2-4 seconds."))
			return
		}

		if testOnly {
			a.vpMu.Lock()
			var prof voiceprint.Profile
			ok := a.vpProfile != nil && a.vpProfile.Valid()
			if ok {
				prof = *a.vpProfile
			}
			a.vpMu.Unlock()
			if !ok {
				a.finishVoiceprintOp("", i18n.T("Record at least one voice sample first."))
				return
			}
			res, err := voiceprint.VerifyPCM(ctx, client, prof, pcm, threshold)
			if err != nil {
				a.finishVoiceprintOp("", err.Error())
				return
			}
			if res.Matched {
				a.finishVoiceprintOp(i18n.T("Matched your voiceprint (score %.2f / %.2f)", res.Score, res.Threshold), "")
			} else {
				a.finishVoiceprintOp(i18n.T("Did not match your voiceprint (score %.2f / %.2f)", res.Score, res.Threshold), "")
			}
			return
		}

		vec, err := client.Encode(ctx, speech)
		if err != nil {
			a.finishVoiceprintOp("", err.Error())
			return
		}

		a.vpMu.Lock()
		existing := a.vpProfile
		a.vpMu.Unlock()
		updated, err := voiceprint.AppendSample(existing, models.AuxVoiceprintCAMPP, vec, time.Now())
		if err != nil {
			a.finishVoiceprintOp("", err.Error())
			return
		}
		if a.lib != nil && a.lib.store != nil {
			if err := voiceprint.SaveProfile(ctx, a.lib.store.Documents(), updated); err != nil {
				a.finishVoiceprintOp("", err.Error())
				return
			}
		}
		a.vpMu.Lock()
		a.vpProfile = &updated
		a.vpMu.Unlock()
		a.finishVoiceprintOp(i18n.N(updated.SampleCount(), "Enrolled %d voice sample", "Enrolled %d voice samples", updated.SampleCount()), "")
	})
}

func (a *app) finishVoiceprintOp(status, errMsg string) {
	a.post(func() {
		a.vpBusy = false
		a.vpStatus = status
		a.vpError = errMsg
		a.vpSeq++
	})
}

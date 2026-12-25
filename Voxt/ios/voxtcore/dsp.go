package voxtcore

import (
	"encoding/base64"

	"github.com/sgl-project/sglang-omni/Voxt/internal/dsp"
)

// AudioCleanRequest runs the shared Go noise-floor-adaptive audio front-end
// (95 Hz 4th-order high-pass + quiet/whisper soft AGC + peak limiter) over
// 16 kHz mono little-endian PCM16 audio.
type AudioCleanRequest struct {
	PCMBase64  string              `json:"pcmBase64"`
	SampleRate int                 `json:"sampleRate,omitempty"`
	Profile    string              `json:"profile,omitempty"`
	Params     *dsp.AdaptiveParams `json:"params,omitempty"`
}

// AudioCleanResult returns the cleaned PCM16 bytes and acoustic metrics.
type AudioCleanResult struct {
	PCMBase64 string             `json:"pcmBase64"`
	Report    dsp.AdaptiveReport `json:"report"`
}

// CleanAudio applies the shared Voxt/internal/dsp adaptive front-end.
func CleanAudio(req AudioCleanRequest) (AudioCleanResult, error) {
	pcm, err := base64.StdEncoding.DecodeString(req.PCMBase64)
	if err != nil {
		return AudioCleanResult{}, &Error{Code: CodeParams, Message: err.Error()}
	}
	params := dsp.AdaptiveParamsForProfile(req.Profile)
	if req.Params != nil {
		params = *req.Params
	}
	cleaned, rep := dsp.ProcessAdaptiveFile(pcm, req.SampleRate, params)
	return AudioCleanResult{
		PCMBase64: base64.StdEncoding.EncodeToString(cleaned),
		Report:    rep,
	}, nil
}

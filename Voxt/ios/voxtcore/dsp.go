package voxtcore

import (
	"encoding/base64"

	"github.com/sgl-project/sglang-omni/Voxt/internal/dsp"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

// AudioCleanRequest runs the shared Go audio front-end (dsp.ProcessFile:
// high-pass filter, speech-leveling gain, and peak limiter) over 16 kHz mono
// little-endian PCM16 audio.
type AudioCleanRequest struct {
	PCMBase64  string      `json:"pcmBase64"`
	SampleRate int         `json:"sampleRate,omitempty"`
	Params     *dsp.Params `json:"params,omitempty"`
}

// AudioCleanReport mirrors dsp.Report with JSON tags for the Swift bridge.
type AudioCleanReport struct {
	HighPass        bool    `json:"highPass"`
	Level           bool    `json:"level"`
	FloorDB         float64 `json:"floorDB"`
	SpeechDB        float64 `json:"speechDB"`
	PeakDB          float64 `json:"peakDB"`
	GainDB          float64 `json:"gainDB"`
	Limited         int     `json:"limited"`
	Clipped         int     `json:"clipped"`
	DenoiseBypassed bool    `json:"denoiseBypassed"`
	DenoiseWetMix   float64 `json:"denoiseWetMix"`
	DenoiseTrigger  string  `json:"denoiseTrigger,omitempty"`
	VADSidechain    bool    `json:"vadSidechain"`
	PreFloorDB      float64 `json:"preFloorDB"`
	PreSNRDB        float64 `json:"preSNRDB"`
	PostSNRDB       float64 `json:"postSNRDB"`
	NoiseDropDB     float64 `json:"noiseDropDB"`
}

// AudioCleanResult returns the cleaned PCM16 bytes and acoustic metrics.
type AudioCleanResult struct {
	PCMBase64 string           `json:"pcmBase64"`
	Report    AudioCleanReport `json:"report"`
}

// CleanAudio applies the shared Voxt/internal/dsp.ProcessFile front-end.
func CleanAudio(req AudioCleanRequest) (AudioCleanResult, error) {
	pcm, err := base64.StdEncoding.DecodeString(req.PCMBase64)
	if err != nil {
		return AudioCleanResult{}, &Error{Code: CodeParams, Message: err.Error()}
	}
	var params dsp.Params
	if req.Params != nil {
		params = *req.Params
	}
	res := dsp.ProcessFile(pcm, req.SampleRate, params, vad.Params{})
	return AudioCleanResult{
		PCMBase64: base64.StdEncoding.EncodeToString(res.PCM),
		Report: AudioCleanReport{
			HighPass:        res.Report.HighPass,
			Level:           res.Report.Level,
			FloorDB:         res.Report.FloorDB,
			SpeechDB:        res.Report.SpeechDB,
			PeakDB:          res.Report.PeakDB,
			GainDB:          res.Report.GainDB,
			Limited:         res.Report.Limited,
			Clipped:         res.Report.Clipped,
			DenoiseBypassed: res.Report.DenoiseBypassed,
			DenoiseWetMix:   res.Report.DenoiseWetMix,
			DenoiseTrigger:  res.Report.DenoiseTrigger,
			VADSidechain:    res.Report.VADSidechain,
			PreFloorDB:      res.Report.PreFloorDB,
			PreSNRDB:        res.Report.PreSNRDB,
			PostSNRDB:       res.Report.PostSNRDB,
			NoiseDropDB:     res.Report.NoiseDropDB,
		},
	}, nil
}

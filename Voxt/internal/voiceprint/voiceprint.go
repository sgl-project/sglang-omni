// Package voiceprint implements local owner voiceprint enrollment and
// speaker verification using 3D-Speaker CAM++ embeddings.
package voiceprint

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

const (
	Dim              = 192
	SampleRate       = 16000
	DefaultThreshold = 0.55
	MinThreshold     = 0.30
	MaxThreshold     = 0.90
	// MinSpeechDuration is the shortest voiced audio accepted for reliable verification.
	MinSpeechDuration = 400 * time.Millisecond
	// MaxVerifyDuration caps audio sent to CAM++ so verification stays fast (~20 ms).
	MaxVerifyDuration = 12 * time.Second
	DocumentKey       = "voiceprint:owner"
)

var (
	ErrNotEnrolled = errors.New("voiceprint is not enrolled")
	ErrTooShort    = errors.New("recording has too little speech for voiceprint matching")
	ErrInvalidVec  = errors.New("invalid speaker embedding vector")
)

// Vector is one 192-dimensional speaker embedding.
type Vector [Dim]float32

// Profile holds the enrolled owner's L2-normalized centroid and reference samples.
type Profile struct {
	Version   int         `json:"version"`
	ModelID   string      `json:"model_id"`
	UpdatedAt time.Time   `json:"updated_at"`
	Centroid  []float32   `json:"centroid"`
	Samples   [][]float32 `json:"samples,omitempty"`
}

// Result is the outcome of verifying one recording against a Profile.
type Result struct {
	Matched        bool
	Score          float64
	Threshold      float64
	SpeechDuration time.Duration
}

// Encoder turns mono 16 kHz PCM16 audio into a speaker embedding.
type Encoder interface {
	Encode(ctx context.Context, pcm []byte) (Vector, error)
}

// ClampThreshold normalizes threshold into [MinThreshold, MaxThreshold],
// returning DefaultThreshold when threshold <= 0.
func ClampThreshold(threshold float64) float64 {
	if threshold <= 0 || math.IsNaN(threshold) || math.IsInf(threshold, 0) {
		return DefaultThreshold
	}
	if threshold < MinThreshold {
		return MinThreshold
	}
	if threshold > MaxThreshold {
		return MaxThreshold
	}
	return threshold
}

// Normalize scales v to unit L2 length.
func Normalize(v Vector) (Vector, error) {
	var sum float64
	for _, x := range v {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			return Vector{}, ErrInvalidVec
		}
		sum += float64(x) * float64(x)
	}
	norm := math.Sqrt(sum)
	if norm <= 1e-12 {
		return Vector{}, ErrInvalidVec
	}
	var out Vector
	inv := float32(1.0 / norm)
	for i, x := range v {
		out[i] = x * inv
	}
	return out, nil
}

// Cosine returns the cosine similarity of two unit-normalized vectors.
func Cosine(a, b Vector) float64 {
	var dot float64
	for i := range Dim {
		dot += float64(a[i]) * float64(b[i])
	}
	return dot
}

func sliceToVector(s []float32) (Vector, error) {
	if len(s) != Dim {
		return Vector{}, fmt.Errorf("%w: got length %d, want %d", ErrInvalidVec, len(s), Dim)
	}
	var v Vector
	copy(v[:], s)
	return Normalize(v)
}

// BuildProfile creates an owner Profile from one or more sample embeddings.
func BuildProfile(modelID string, vectors []Vector, now time.Time) (Profile, error) {
	if len(vectors) == 0 {
		return Profile{}, ErrNotEnrolled
	}
	var acc [Dim]float64
	samples := make([][]float32, 0, len(vectors))
	for _, raw := range vectors {
		u, err := Normalize(raw)
		if err != nil {
			return Profile{}, err
		}
		for i := range Dim {
			acc[i] += float64(u[i])
		}
		cp := make([]float32, Dim)
		copy(cp, u[:])
		samples = append(samples, cp)
	}
	var avg Vector
	for i := range Dim {
		avg[i] = float32(acc[i] / float64(len(vectors)))
	}
	centroid, err := Normalize(avg)
	if err != nil {
		return Profile{}, err
	}
	cSlice := make([]float32, Dim)
	copy(cSlice, centroid[:])
	return Profile{
		Version:   1,
		ModelID:   modelID,
		UpdatedAt: now.UTC(),
		Centroid:  cSlice,
		Samples:   samples,
	}, nil
}

// AppendSample adds a new sample embedding to an existing profile (or creates one).
func AppendSample(existing *Profile, modelID string, sample Vector, now time.Time) (Profile, error) {
	var vectors []Vector
	if existing != nil && existing.Valid() {
		for _, s := range existing.Samples {
			if v, err := sliceToVector(s); err == nil {
				vectors = append(vectors, v)
			}
		}
		if len(vectors) == 0 {
			if c, err := sliceToVector(existing.Centroid); err == nil {
				vectors = append(vectors, c)
			}
		}
	}
	vectors = append(vectors, sample)
	// Keep at most the 8 most recent samples to keep centroid responsive.
	if len(vectors) > 8 {
		vectors = vectors[len(vectors)-8:]
	}
	return BuildProfile(modelID, vectors, now)
}

// Valid reports whether p holds a usable centroid vector.
func (p Profile) Valid() bool {
	_, err := sliceToVector(p.Centroid)
	return err == nil
}

// SampleCount returns the number of enrolled samples in p.
func (p Profile) SampleCount() int {
	if len(p.Samples) > 0 {
		return len(p.Samples)
	}
	if p.Valid() {
		return 1
	}
	return 0
}

// Score computes similarity between candidate embedding v and enrolled profile p.
// Blending centroid similarity with best-sample similarity handles natural
// tone/microphone variation while rejecting distinct speakers.
func Score(p Profile, v Vector) (float64, error) {
	centroid, err := sliceToVector(p.Centroid)
	if err != nil {
		return 0, ErrNotEnrolled
	}
	u, err := Normalize(v)
	if err != nil {
		return 0, err
	}
	cSim := Cosine(centroid, u)
	if len(p.Samples) == 0 {
		return cSim, nil
	}
	bestSample := -1.0
	for _, raw := range p.Samples {
		sv, err := sliceToVector(raw)
		if err != nil {
			continue
		}
		if s := Cosine(sv, u); s > bestSample {
			bestSample = s
		}
	}
	if bestSample < -0.5 {
		return cSim, nil
	}
	return 0.7*cSim + 0.3*bestSample, nil
}

// PrepareSpeech strips non-speech pauses via VAD and caps duration to MaxVerifyDuration.
func PrepareSpeech(pcm []byte) ([]byte, time.Duration) {
	if len(pcm) < 2 {
		return nil, 0
	}
	pcm = pcm[:len(pcm)&^1]
	params := vad.Defaults()
	analysis := vad.Analyze(pcm, SampleRate, params)
	compacted := vad.Compact(pcm, SampleRate, analysis, params)
	speech := compacted.PCM
	if pcmDuration(len(speech)) < MinSpeechDuration {
		speech = pcm
	}
	maxBytes := int(MaxVerifyDuration/time.Second) * SampleRate * 2
	if len(speech) > maxBytes {
		speech = speech[:maxBytes]
	}
	return speech, pcmDuration(len(speech))
}

func pcmDuration(nBytes int) time.Duration {
	samples := nBytes / 2
	return time.Duration(samples) * time.Second / SampleRate
}

// VerifyPCM encodes the speech in pcm and checks it against profile p.
func VerifyPCM(ctx context.Context, enc Encoder, p Profile, pcm []byte, threshold float64) (Result, error) {
	if !p.Valid() {
		return Result{}, ErrNotEnrolled
	}
	speech, dur := PrepareSpeech(pcm)
	if dur < MinSpeechDuration {
		return Result{Threshold: ClampThreshold(threshold), SpeechDuration: dur}, ErrTooShort
	}
	vec, err := enc.Encode(ctx, speech)
	if err != nil {
		return Result{}, err
	}
	score, err := Score(p, vec)
	if err != nil {
		return Result{}, err
	}
	th := ClampThreshold(threshold)
	return Result{
		Matched:        score >= th,
		Score:          score,
		Threshold:      th,
		SpeechDuration: dur,
	}, nil
}

// LoadProfile reads the enrolled voiceprint profile from the store.
func LoadProfile(ctx context.Context, docs store.Documents) (Profile, bool, error) {
	if docs == nil {
		return Profile{}, false, nil
	}
	raw, ok, err := docs.Get(ctx, DocumentKey)
	if err != nil || !ok || len(raw) == 0 {
		return Profile{}, false, err
	}
	var p Profile
	if err := json.Unmarshal(raw, &p); err != nil {
		return Profile{}, false, err
	}
	if !p.Valid() {
		return Profile{}, false, nil
	}
	return p, true, nil
}

// SaveProfile persists the enrolled owner profile locally in the store.
func SaveProfile(ctx context.Context, docs store.Documents, p Profile) error {
	if docs == nil {
		return errors.New("voiceprint store unavailable")
	}
	if !p.Valid() {
		return ErrInvalidVec
	}
	raw, err := json.Marshal(p)
	if err != nil {
		return err
	}
	return docs.Put(ctx, DocumentKey, raw)
}

// DeleteProfile clears the enrolled owner voiceprint profile.
func DeleteProfile(ctx context.Context, docs store.Documents) error {
	if docs == nil {
		return nil
	}
	return docs.Put(ctx, DocumentKey, []byte("{}"))
}

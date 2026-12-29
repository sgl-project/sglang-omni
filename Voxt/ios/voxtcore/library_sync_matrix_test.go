package voxtcore

import (
	"context"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/datadir"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestLibraryProtocolSyncMatrix enforces the 6 Mac <-> iOS config sync
// scenarios defined in Voxt/docs/asr-protocol-proposal.md (H6).
func TestLibraryProtocolSyncMatrix(t *testing.T) {
	ctx := context.Background()

	// S1: Mac local MLX (asr.moss) + saved remote moss -> iOS must import saved
	// remotes & dictionary without hijacking iOS's active speech engine.
	t.Run("S1_MacLocalMLX_DoesNotHijack_iOS", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "s1.voxtlibrary")
		err := datadir.WritePortable(ctx, datadir.PortableLibrary{
			Settings: settings.Portable{
				MainLanguage: "zh-Hans",
				Transcribe:   settings.PortableFeature{ASR: "asr.moss", LLM: "openai", Cleanup: true},
				ASR: []settings.Provider{
					{ID: "moss", Endpoint: "https://api.mosi.cn/v1/audio/transcriptions", Model: "moss-transcribe-diarize-pro"},
				},
				LLM: []settings.Provider{{ID: "openai", Model: "gpt-4.1-mini"}},
			},
			Terms: []store.Term{{Term: "RadixArk", Enabled: true}, {Term: "SGLang", Enabled: true}},
		}, p)
		if err != nil {
			t.Fatalf("write: %v", err)
		}
		out, err := ReadLibrary(ctx, p, nil)
		if err != nil {
			t.Fatalf("read: %v", err)
		}
		if out.Speech != nil {
			t.Fatalf("Speech = %+v, want nil (Mac local MLX must not hijack iOS)", out.Speech)
		}
		if !slices.Contains(out.Skipped, SkippedLocalASR) {
			t.Fatalf("Skipped = %v, want %q", out.Skipped, SkippedLocalASR)
		}
		if len(out.SpeechProviders) != 1 || out.SpeechProviders[0].Preset != "moss" {
			t.Fatalf("SpeechProviders = %+v, want saved moss preserved", out.SpeechProviders)
		}
	})

	// S2: Mac loopback 127.0.0.1 endpoint -> iOS must skip loopback URLs.
	t.Run("S2_MacLoopback127_Skipped_On_iOS", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "s2.voxtlibrary")
		err := datadir.WritePortable(ctx, datadir.PortableLibrary{
			Settings: settings.Portable{
				Transcribe: settings.PortableFeature{ASR: "moss"},
				ASR: []settings.Provider{
					{ID: "moss", Endpoint: "http://127.0.0.1:8000/v1/audio/transcriptions", Model: "OpenMOSS-Team/MOSS-Transcribe-Diarize"},
				},
			},
		}, p)
		if err != nil {
			t.Fatalf("write: %v", err)
		}
		out, err := ReadLibrary(ctx, p, nil)
		if err != nil {
			t.Fatalf("read: %v", err)
		}
		if out.Speech != nil || len(out.SpeechProviders) != 0 {
			t.Fatalf("loopback leaked into iOS: speech=%+v providers=%+v", out.Speech, out.SpeechProviders)
		}
		if !slices.Contains(out.Skipped, SkippedLocalASR) {
			t.Fatalf("Skipped = %v, want %q", out.Skipped, SkippedLocalASR)
		}
	})

	// S3: Mac HTTPS self-hosted CUDA MTD -> iOS imports and activates cleanly.
	t.Run("S3_MacHTTPS_CUDA_MTD_Imports_On_iOS", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "s3.voxtlibrary")
		err := datadir.WritePortable(ctx, datadir.PortableLibrary{
			Settings: settings.Portable{
				Transcribe: settings.PortableFeature{ASR: "moss"},
				ASR: []settings.Provider{
					{
						ID:                "moss",
						Endpoint:          "https://mtd.example.ts.net/v1/audio/transcriptions",
						Model:             "OpenMOSS-Team/MOSS-Transcribe-Diarize",
						RecognitionPrompt: "custom hint",
					},
				},
			},
		}, p)
		if err != nil {
			t.Fatalf("write: %v", err)
		}
		out, err := ReadLibrary(ctx, p, nil)
		if err != nil {
			t.Fatalf("read: %v", err)
		}
		if out.Speech == nil || out.Speech.Endpoint != "https://mtd.example.ts.net/v1/audio/transcriptions" || out.Speech.RecognitionPrompt != "custom hint" {
			t.Fatalf("Speech = %+v, want HTTPS CUDA endpoint + recognitionPrompt", out.Speech)
		}
	})

	// S4: iOS on-device (Speech == nil) + saved remote moss -> Mac keeps local MLX.
	t.Run("S4_iOSOnDevice_DoesNotClobber_MacLocalMLX", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "s4.voxtlibrary")
		in := Library{
			MainLanguage: "zh-Hans",
			Speech:       nil,
			SpeechProviders: []SpeechProvider{
				{Preset: "moss", Endpoint: "https://api.mosi.cn/v1/audio/transcriptions", Model: "moss-transcribe-diarize-pro"},
			},
		}
		if err := WriteLibrary(ctx, p, in); err != nil {
			t.Fatalf("write: %v", err)
		}
		port, err := datadir.ReadPortable(ctx, p)
		if err != nil {
			t.Fatalf("read portable: %v", err)
		}
		mac := settings.Defaults()
		mac.Features.Transcribe.ASR = "asr.moss"
		port.Settings.Apply(&mac)
		if mac.Features.Transcribe.ASR != "asr.moss" {
			t.Fatalf("Mac Transcribe.ASR = %q, want asr.moss preserved", mac.Features.Transcribe.ASR)
		}
	})

	// S5: Multi-custom ASR slot custom-2 + recognitionPrompt round-trip losslessly.
	t.Run("S5_Custom2_MultiSlot_RoundTrip", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "s5.voxtlibrary")
		in := Library{
			Speech: &SpeechProvider{
				Preset:            "custom-2",
				Endpoint:          "https://sglang.example.com/v1/audio/transcriptions",
				Model:             "OpenMOSS-Team/MOSS-Transcribe-Diarize",
				RecognitionPrompt: "domain context",
			},
			SpeechProviders: []SpeechProvider{
				{
					Preset:            "custom-2",
					Endpoint:          "https://sglang.example.com/v1/audio/transcriptions",
					Model:             "OpenMOSS-Team/MOSS-Transcribe-Diarize",
					RecognitionPrompt: "domain context",
				},
			},
		}
		if err := WriteLibrary(ctx, p, in); err != nil {
			t.Fatalf("write: %v", err)
		}
		out, err := ReadLibrary(ctx, p, nil)
		if err != nil {
			t.Fatalf("read: %v", err)
		}
		if out.Speech == nil || out.Speech.Preset != "custom-2" || out.Speech.RecognitionPrompt != "domain context" {
			t.Fatalf("custom-2 round-trip failed: speech=%+v providers=%+v", out.Speech, out.SpeechProviders)
		}
	})

	// S6: Dictionary recency ordering preserved (UpdatedAt DESC) so hosted 20-term
	// keyterms cap picks identical terms on Mac and iOS.
	t.Run("S6_DictionaryOrder_MostRecentFirst", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "s6.voxtlibrary")
		base := time.Date(2026, 12, 1, 0, 0, 0, 0, time.UTC)
		terms := make([]store.Term, 25)
		for i := range terms {
			terms[i] = store.Term{
				Term:      "Term-" + string(rune('A'+i)),
				Enabled:   true,
				CreatedAt: base.Add(time.Duration(i) * time.Minute),
				UpdatedAt: base.Add(time.Duration(i) * time.Minute),
			}
		}
		err := datadir.WritePortable(ctx, datadir.PortableLibrary{
			Settings: settings.Portable{Dictionary: settings.PortableDictText{Enabled: true}},
			Terms:    terms,
		}, p)
		if err != nil {
			t.Fatalf("write: %v", err)
		}
		out, err := ReadLibrary(ctx, p, nil)
		if err != nil {
			t.Fatalf("read: %v", err)
		}
		if len(out.Dictionary.Terms) != 25 || out.Dictionary.Terms[0].Term != "Term-Y" || out.Dictionary.Terms[24].Term != "Term-A" {
			t.Fatalf("terms order = [%q .. %q] (len %d), want Term-Y .. Term-A", out.Dictionary.Terms[0].Term, out.Dictionary.Terms[len(out.Dictionary.Terms)-1].Term, len(out.Dictionary.Terms))
		}
	})
}

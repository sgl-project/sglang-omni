package voxtcore

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"math"
	"testing"
)

func TestCallAudioCleanBoostsQuietWhisperAndRejectsRumble(t *testing.T) {
	// 1.0 s quiet silence + 1.5 s quiet 440 Hz tone at -34 dBFS + 45 Hz rumble.
	const rate = 16000
	n := rate * 5 / 2
	pcm := make([]byte, n*2)
	amp := 32768.0 * math.Pow(10, -34.0/20.0) * math.Sqrt2
	rumble := 32768.0 * math.Pow(10, -24.0/20.0) * math.Sqrt2
	for i := range n {
		sec := float64(i) / float64(rate)
		v := rumble * math.Sin(2*math.Pi*45*sec)
		if i >= rate {
			v += amp * math.Sin(2*math.Pi*440*sec)
		}
		s := int16(math.Max(math.Min(math.Round(v), 32767), -32768))
		binary.LittleEndian.PutUint16(pcm[i*2:], uint16(s))
	}

	var calls Calls
	params, err := json.Marshal(AudioCleanRequest{
		PCMBase64:  base64.StdEncoding.EncodeToString(pcm),
		SampleRate: rate,
	})
	if err != nil {
		t.Fatal(err)
	}
	raw := calls.Call("c1", MethodAudioClean, params)
	var resp struct {
		Result AudioCleanResult `json:"result"`
		Error  *Error           `json:"error"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		t.Fatalf("unmarshal %s: %v", string(raw), err)
	}
	if resp.Error != nil {
		t.Fatalf("audio.clean error: %+v", resp.Error)
	}
	out, err := base64.StdEncoding.DecodeString(resp.Result.PCMBase64)
	if err != nil {
		t.Fatalf("decode output: %v", err)
	}
	if len(out) != len(pcm) {
		t.Fatalf("len=%d, want %d", len(out), len(pcm))
	}
	if resp.Result.Report.GainDB < 10.0 {
		t.Fatalf("expected whisper boost >= +10 dB after HPF strips 45 Hz rumble, got %+v", resp.Result.Report)
	}
	if !resp.Result.Report.DenoiseBypassed || resp.Result.Report.DenoiseWetMix != 0 {
		t.Fatalf("expected quiet whisper to auto-bypass GTCRN, got %+v", resp.Result.Report)
	}
}

func TestCallAudioCleanEngagesGTCRNOnCabinNoiseWithoutPumping(t *testing.T) {
	// 2.0 s broadband + low-freq cabin noise at -22 dBFS with a 440 Hz tone in the second half.
	const rate = 16000
	n := rate * 2
	pcm := make([]byte, n*2)
	var state uint64 = 0x123456789abcdef
	nextRand := func() float64 {
		state ^= state >> 12
		state ^= state << 25
		state ^= state >> 27
		u := float64(state*2685821657736338717) / float64(^uint64(0))
		return u*2 - 1
	}
	noiseAmp := 32768.0 * math.Pow(10, -22.0/20.0) * math.Sqrt(3)
	toneAmp := 32768.0 * math.Pow(10, -18.0/20.0) * math.Sqrt2
	for i := range n {
		sec := float64(i) / float64(rate)
		v := noiseAmp*nextRand() + 0.5*noiseAmp*math.Sin(2*math.Pi*90*sec)
		if i >= rate {
			v += toneAmp * math.Sin(2*math.Pi*440*sec)
		}
		s := int16(math.Max(math.Min(math.Round(v), 32767), -32768))
		binary.LittleEndian.PutUint16(pcm[i*2:], uint16(s))
	}

	var calls Calls
	params, err := json.Marshal(AudioCleanRequest{
		PCMBase64:  base64.StdEncoding.EncodeToString(pcm),
		SampleRate: rate,
	})
	if err != nil {
		t.Fatal(err)
	}
	raw := calls.Call("c2", MethodAudioClean, params)
	var resp struct {
		Result AudioCleanResult `json:"result"`
		Error  *Error           `json:"error"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil {
		t.Fatalf("unmarshal %s: %v", string(raw), err)
	}
	if resp.Error != nil {
		t.Fatalf("audio.clean error: %+v", resp.Error)
	}
	if resp.Result.Report.DenoiseBypassed || resp.Result.Report.DenoiseWetMix <= 0.1 {
		t.Fatalf("expected GTCRN to engage on -22 dBFS cabin noise, got %+v", resp.Result.Report)
	}
	if resp.Result.Report.GainDB != 0 {
		t.Fatalf("expected 0 dB upward gain on noisy cabin, got %+v", resp.Result.Report)
	}
}

func TestCallAudioCleanProfileNoVPIOClose(t *testing.T) {
	const rate = 16000
	n := rate * 2
	pcm := make([]byte, n*2)
	var state uint64 = 0xabcdef0123456789
	nextRand := func() float64 {
		state ^= state >> 12
		state ^= state << 25
		state ^= state >> 27
		u := float64(state*2685821657736338717) / float64(^uint64(0))
		return u*2 - 1
	}
	noiseAmp := 32768.0 * math.Pow(10, -28.0/20.0) * math.Sqrt(3)
	toneAmp := 32768.0 * math.Pow(10, -20.0/20.0) * math.Sqrt2
	for i := range n {
		sec := float64(i) / float64(rate)
		v := noiseAmp*nextRand() + 0.6*noiseAmp*math.Sin(2*math.Pi*120*sec)
		if i >= rate {
			v += toneAmp * math.Sin(2*math.Pi*440*sec)
		}
		s := int16(math.Max(math.Min(math.Round(v), 32767), -32768))
		binary.LittleEndian.PutUint16(pcm[i*2:], uint16(s))
	}

	callWith := func(profile string) AudioCleanResult {
		var calls Calls
		params, err := json.Marshal(AudioCleanRequest{
			PCMBase64:  base64.StdEncoding.EncodeToString(pcm),
			SampleRate: rate,
			Profile:    profile,
		})
		if err != nil {
			t.Fatal(err)
		}
		raw := calls.Call("p1", MethodAudioClean, params)
		var resp struct {
			Result AudioCleanResult `json:"result"`
			Error  *Error           `json:"error"`
		}
		if err := json.Unmarshal(raw, &resp); err != nil {
			t.Fatalf("unmarshal %s: %v", string(raw), err)
		}
		if resp.Error != nil {
			t.Fatalf("audio.clean error: %+v", resp.Error)
		}
		return resp.Result
	}

	def := callWith("")
	nv := callWith("no_vpio_close")
	if def.Report.HighPassHz != 95 {
		t.Fatalf("expected default HighPassHz=95, got %.1f", def.Report.HighPassHz)
	}
	if nv.Report.HighPassHz != 140 {
		t.Fatalf("expected no_vpio_close HighPassHz=140, got %.1f", nv.Report.HighPassHz)
	}
	if nv.Report.DenoiseWetMix <= def.Report.DenoiseWetMix {
		t.Fatalf("expected no_vpio_close wet (%.2f) > default wet (%.2f)", nv.Report.DenoiseWetMix, def.Report.DenoiseWetMix)
	}
}

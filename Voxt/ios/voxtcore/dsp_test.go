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
}

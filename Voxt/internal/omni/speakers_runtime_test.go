package omni

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/speaker"
)

// TestSpeakersRealRuntime runs Speakers on a real native runtime
// (VOXTNEW_OMNI_RUNTIME) with the native CI's data root
// (VOXTNEW_SPEAKER_CI_DATA: ci/provision.py's, with the Sortformer
// checkpoint): clips fed as a meeting feeds them, in 200 ms packets, label
// the same speakers at the same times as the golden's 4.96 s feeds (Voxt
// 1.x's) on nine frames in ten at least (12-29, RTX 5090: 98.4% and 97.5%).
func TestSpeakersRealRuntime(t *testing.T) {
	root := os.Getenv("VOXTNEW_SPEAKER_CI_DATA")
	if os.Getenv(EnvRuntime) == "" || root == "" {
		t.Skip("set VOXTNEW_OMNI_RUNTIME and VOXTNEW_SPEAKER_CI_DATA (sglang_omni_mlx/native/ci/provision.py's data root)")
	}
	bin, err := Locate("")
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile("../../../sglang_omni_mlx/native/ci/golden/sortformer-4spk-v2.1.json")
	if err != nil {
		t.Fatal(err)
	}
	var golden struct {
		Clips map[string]struct {
			Probabilities string `json:"probabilities"`
		} `json:"clips"`
	}
	if err := json.Unmarshal(raw, &golden); err != nil {
		t.Fatal(err)
	}
	rt := NewRuntime(Config{Binary: bin, Log: func(level, msg string) { t.Logf("%s %s", level, msg) }})
	defer rt.Close()
	m, err := NewSpeakers(rt, filepath.Join(root, "models", "mlx-community_diar_streaming_sortformer_4spk-v2.1-fp16"))
	if err != nil {
		t.Fatal(err)
	}
	for _, id := range []string{"0064_en_mid", "0344_en_long"} {
		wav, err := os.ReadFile(filepath.Join(root, "corpus", "v1", "clips", id+".wav"))
		if err != nil {
			t.Fatal(err)
		}
		pcm, _, _, err := asr.ReadWAV(wav)
		if err != nil {
			t.Fatal(err)
		}
		stream, err := m.Open(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		var frames []speaker.Frame
		for rest := pcm; len(rest) > 0; {
			n := min(len(rest), asr.BytesPerSecond/5)
			got, err := stream.Push(t.Context(), rest[:n])
			if err != nil {
				t.Fatal(err)
			}
			frames = append(frames, got...)
			rest = rest[n:]
		}
		_ = stream.Close()
		want, err := base64.StdEncoding.DecodeString(golden.Clips[id].Probabilities)
		if err != nil {
			t.Fatal(err)
		}
		if agree := goldenAgreement(frames, want); agree < 0.9 {
			t.Errorf("%s: %.3f of the frames agree with the golden, want 0.9", id, agree)
		} else {
			t.Logf("%s: %.3f of the frames agree with the golden", id, agree)
		}
	}
}

// goldenAgreement is the share of 10 ms steps, up to the last frame, where
// each speaker's probability is over 0.5 in frames as in the golden (4.96 s
// feeds of 63 frames each), under the best renaming of the four speakers.
func goldenAgreement(frames []speaker.Frame, golden []byte) float64 {
	const feed, perFeed = 4960 * time.Millisecond, 63
	rows := len(golden) / 4 / sortformerSlots
	goldenAt := func(at time.Duration) (row [sortformerSlots]bool) {
		i := min(int(at/feed)*perFeed+int((at%feed)*perFeed/feed), rows-1)
		for s := range row {
			row[s] = math.Float32frombits(binary.LittleEndian.Uint32(golden[(i*sortformerSlots+s)*4:])) > 0.5
		}
		return row
	}
	best := 0.0
	for _, perm := range permutations(sortformerSlots) {
		same, steps, f := 0, 0, 0
		for at := 5 * time.Millisecond; at < frames[len(frames)-1].End; at += 10 * time.Millisecond {
			for frames[f].End <= at {
				f++
			}
			g := goldenAt(at)
			ok := true
			for s := range sortformerSlots {
				ok = ok && (frames[f].Scores[perm[s]] > 0.5) == g[s]
			}
			if ok {
				same++
			}
			steps++
		}
		best = max(best, float64(same)/float64(steps))
	}
	return best
}

func permutations(n int) [][]int {
	if n == 1 {
		return [][]int{{0}}
	}
	var out [][]int
	for _, p := range permutations(n - 1) {
		for i := 0; i <= len(p); i++ {
			q := append(append(append([]int{}, p[:i]...), n-1), p[i:]...)
			out = append(out, q)
		}
	}
	return out
}

package main

// The speech models' wait after Stop and error rates over the native
// runtime's frozen corpus, what Mac Metal CI's voxt-asr suite runs every
// night (.github/workflows/mac-metal-ci.yaml). VOXTNEW_EVAL_DATA is the
// folder sglang_omni_mlx/native/ci/provision.py fills: models/ORG_NAME and
// corpus/v1.
//
//	VOXTNEW_EVAL=1 VOXTNEW_EVAL_DATA=DIR VOXTNEW_OMNI_RUNTIME=DIR \
//	  go test -count=1 -timeout 1h -run '^TestEvalFinal$' -v ./app
//
// VOXTNEW_EVAL_ASR=ID,… picks the models, VOXTNEW_EVAL_PACE the replay's
// speed, and VOXTNEW_EVAL_QUICK=1 runs a few recordings of each kind.
// VOXTNEW_EVAL_OUT=DIR gets the tables (asr-final.md), every recognition
// (asr-final.json) and the servers' log (asr-final.log).

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/eval"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

const (
	// finalPace is how much faster than real time a recording is replayed,
	// up to its last finalRealTime: by then the previews have caught up, so
	// Stop finds the server as a real dictation leaves it.
	finalPace     = 4
	finalRealTime = 10 * time.Second
	// stopAfterSpeech is how long after the last word the user presses Stop.
	stopAfterSpeech = 800 * time.Millisecond
)

// finalKinds are the recordings replayed for the wait after Stop, spread
// over each stratum of the corpus.
var finalKinds = []struct {
	stratum string
	clips   int
}{{"en_short", 8}, {"en_mid", 8}, {"en_long", 4}, {"zh_short", 8}, {"zh_mid", 8}, {"zh_long", 4}}

// corpusClip is a line of the corpus's manifest, with its audio.
type corpusClip struct {
	ID        string `json:"id"`
	Stratum   string `json:"stratum"`
	Lang      string `json:"lang"`
	Reference string `json:"reference"`
	pcm       []byte
}

// finalRecord is one recognition in asr-final.json: a replayed recording
// (WaitMS, after Stop) or a whole one (its error rate).
type finalRecord struct {
	Model   string  `json:"model"`
	Clip    string  `json:"clip"`
	Stratum string  `json:"stratum"`
	Seconds float64 `json:"seconds"`
	Way     string  `json:"way"` // replayed, whole
	WaitMS  float64 `json:"waitMs"`
	Error   float64 `json:"error"`
	Text    string  `json:"text"`
}

func TestEvalFinal(t *testing.T) {
	e := evalSetup(t)
	data := os.Getenv("VOXTNEW_EVAL_DATA")
	if data == "" {
		t.Skip("set VOXTNEW_EVAL_DATA to the native runtime's CI data")
	}
	pace := float64(finalPace)
	if env := os.Getenv("VOXTNEW_EVAL_PACE"); env != "" {
		v, err := strconv.ParseFloat(env, 64)
		if err != nil || v <= 0 {
			t.Fatalf("VOXTNEW_EVAL_PACE=%q: want a number over 0", env)
		}
		pace = v
	}
	ids := []string{models.ASRAccurate, models.ASRMoss}
	if env := strings.TrimSpace(os.Getenv("VOXTNEW_EVAL_ASR")); env != "" {
		ids = strings.Split(env, ",")
	}
	clips := corpusClips(t, filepath.Join(data, "corpus", "v1"))
	server, err := omni.Locate("")
	if err != nil {
		t.Fatal(err)
	}
	// The servers write a line for every preview: a file of their own.
	logs := log.New(io.Discard, "", log.LstdFlags|log.Lmicroseconds)
	if e.out != "" {
		if err := os.MkdirAll(e.out, 0o755); err != nil {
			t.Fatal(err)
		}
		f, err := os.Create(filepath.Join(e.out, "asr-final.log"))
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		logs.SetOutput(f)
	}
	rt := omni.NewRuntime(omni.Config{Binary: server, Log: func(level, msg string) { logs.Printf("%s: %s", level, msg) }})
	defer rt.Close()
	silero, err := omni.NewVAD(rt, ciModel(t, data, models.VADSilero))
	if err != nil {
		t.Fatal(err)
	}

	waits := table{head: []string{"model", "recordings", "audio", "median wait", "longest wait"}}
	rates := table{head: []string{"model", "speech", "recordings", "error rate", "sub / del / ins", "speed"}}
	var records []finalRecord
	for _, id := range ids {
		m, _ := models.Lookup(id)
		a, err := omni.NewASR(rt, id, ciModel(t, data, id))
		if err != nil {
			t.Fatal(err)
		}
		a = a.WithDraft(ciModel(t, data, m.Draft)).WithVAD(silero)
		records = append(records, evalWaits(t, a, m.Name, clips, pace, e.quick, &waits)...)
		records = append(records, evalErrors(t, a, m.Name, clips, e.quick, &rates)...)
		rt.Unload(id)
	}

	e.report(t, "asr-final.md", fmt.Sprintf("# Voxt speech recognition\n\n%s\n\n"+
		"## Wait after Stop\n\nFrom Stop, %s after the last word, to the Final text, with clean-up on. The recordings are replayed at %g× real time, the last %s at 1×.\n\n%s\n"+
		"## Error rate\n\nEach recording recognised whole. Speed is audio time over recognition time.\n\n%s",
		mtdMachineNote(), ms(stopAfterSpeech), pace, finalRealTime, waits.String(), rates.String()))
	if e.out != "" {
		b, err := json.MarshalIndent(records, "", " ")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(e.out, "asr-final.json"), b, 0o644); err != nil {
			t.Error(err)
		}
	}
}

// evalWaits replays the recordings of finalKinds as dictations, after one
// that is not kept (the server loads and compiles its kernels), and adds a
// row per kind.
func evalWaits(t *testing.T, a *omni.ASR, model string, clips []corpusClip, pace float64, quick bool, tb *table) []finalRecord {
	t.Helper()
	replay := func(c corpusClip) (text string, wait, length time.Duration, err error) {
		pcm := untilStop(c.pcm)
		// EarlyPieces: a session with clean-up on asks for them.
		res, err := asr.StreamAll(context.Background(), a, asr.StreamRequest{SampleRate: asr.SampleRate, Lang: c.Lang, EarlyPieces: true}, pcm,
			asr.Feed{Pace: pace, RealTimeTail: finalRealTime, OnFinal: func(d time.Duration) { wait = d }})
		return res.Text, wait, asr.Duration(pcm, asr.SampleRate), err
	}
	if _, _, _, err := replay(clips[1]); err != nil {
		t.Errorf("%s: %s: %v", model, clips[1].ID, err)
	}
	var records []finalRecord
	for _, kind := range finalKinds {
		n := kind.clips
		if quick {
			n = 2
		}
		var took []time.Duration
		var audio time.Duration
		for _, c := range evenly(clips, kind.stratum, n) {
			text, wait, length, err := replay(c)
			if err != nil || strings.TrimSpace(text) == "" {
				t.Errorf("%s: %s: text %q, %v", model, c.ID, text, err)
				continue
			}
			took = append(took, wait)
			audio += length
			records = append(records, finalRecord{Model: model, Clip: c.ID, Stratum: c.Stratum, Seconds: length.Seconds(),
				Way: "replayed", WaitMS: float64(wait.Microseconds()) / 1000, Error: eval.Compare(c.Reference, text).Rate(), Text: text})
		}
		if len(took) > 0 {
			tb.add(model, fmt.Sprintf("%d %s", len(took), kind.stratum), fmt.Sprintf("%.0f s each", audio.Seconds()/float64(len(took))), ms(median(took)), ms(maxOf(took)))
		}
	}
	return records
}

// evalErrors recognises every English and Chinese recording whole and
// adds the word error rate of the one, the character error rate of the
// other.
func evalErrors(t *testing.T, a *omni.ASR, model string, clips []corpusClip, quick bool, tb *table) []finalRecord {
	t.Helper()
	var records []finalRecord
	for _, l := range []struct{ code, name string }{{"en", "English (WER)"}, {"zh", "Chinese (CER)"}} {
		var sum eval.Score
		var audio, took time.Duration
		n := 0
		for i, c := range clips {
			if c.Lang != l.code || quick && i%8 != 0 {
				continue
			}
			start := time.Now()
			res, err := a.Transcribe(context.Background(), asr.FileRequest{Audio: c.pcm, Format: "pcm", Lang: c.Lang})
			wait := time.Since(start)
			if err != nil || strings.TrimSpace(res.Text) == "" {
				t.Errorf("%s: %s: text %q, %v", model, c.ID, res.Text, err)
				continue
			}
			score := eval.Compare(c.Reference, res.Text)
			sum, audio, took, n = sum.Add(score), audio+asr.Duration(c.pcm, asr.SampleRate), took+wait, n+1
			records = append(records, finalRecord{Model: model, Clip: c.ID, Stratum: c.Stratum, Seconds: asr.Duration(c.pcm, asr.SampleRate).Seconds(),
				Way: "whole", WaitMS: float64(wait.Microseconds()) / 1000, Error: score.Rate(), Text: res.Text})
		}
		if n > 0 {
			tb.add(model, l.name, n, fmt.Sprintf("%.2f%%", 100*sum.Rate()), fmt.Sprintf("%d / %d / %d", sum.Sub, sum.Del, sum.Ins), fmt.Sprintf("%.0f×", audio.Seconds()/took.Seconds()))
		}
	}
	return records
}

// corpusClips reads the corpus in dir with its audio.
func corpusClips(t *testing.T, dir string) []corpusClip {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(dir, "manifest.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	var clips []corpusClip
	for line := range bytes.Lines(b) {
		var c corpusClip
		if err := json.Unmarshal(line, &c); err != nil {
			t.Fatal(err)
		}
		wav, err := os.ReadFile(filepath.Join(dir, "clips", c.ID+".wav"))
		if err != nil {
			t.Fatal(err)
		}
		pcm, rate, channels, err := asr.ReadWAV(wav)
		if err != nil || rate != asr.SampleRate || channels != 1 {
			t.Fatalf("%s: want 16 kHz mono PCM16 (%d Hz × %d, %v)", c.ID, rate, channels, err)
		}
		c.pcm = pcm
		clips = append(clips, c)
	}
	return clips
}

// evenly is n recordings of a stratum, spread over it.
func evenly(clips []corpusClip, stratum string, n int) []corpusClip {
	var all, out []corpusClip
	for _, c := range clips {
		if c.Stratum == stratum {
			all = append(all, c)
		}
	}
	n = min(n, len(all))
	for i := range n {
		out = append(out, all[i*len(all)/n])
	}
	return out
}

// untilStop is a recording as the user stops it: its speech, then a quiet
// room for stopAfterSpeech.
func untilStop(pcm []byte) []byte {
	// Speech ends at its last word only once a hangover of quiet follows;
	// a recording with less would keep its own quiet end.
	p := vad.Defaults()
	quiet := asr.Silence(time.Duration(p.HangoverMS+p.FrameMS) * time.Millisecond)
	segs := vad.Analyze(slices.Concat(pcm, quiet), asr.SampleRate, p).Segments
	if len(segs) > 0 {
		pcm = pcm[:min(len(pcm), 2*segs[len(segs)-1].End)]
	}
	return padAudio(pcm, stopAfterSpeech.Seconds(), -75, 1)
}

// TestUntilStop stops stopAfterSpeech after the speech, however much quiet
// the recording ends with.
func TestUntilStop(t *testing.T) {
	for _, quiet := range []time.Duration{0, 200, 280, 400} {
		pcm := untilStop(slices.Concat(tone(1), asr.Silence(quiet*time.Millisecond)))
		if d := asr.Duration(pcm, asr.SampleRate); d != time.Second+stopAfterSpeech {
			t.Errorf("%d ms of quiet: Stop at %v, want %v", quiet, d, time.Second+stopAfterSpeech)
		}
	}
}

// ciModel is catalogue model id's folder in the CI data ("" for no model).
func ciModel(t *testing.T, data, id string) string {
	t.Helper()
	if id == "" {
		return ""
	}
	m, _ := models.Lookup(id)
	dir := filepath.Join(data, "models", strings.ReplaceAll(m.Repo, "/", "_"))
	if _, err := os.Stat(dir); err != nil {
		t.Fatalf("%s: %v (provision.py and provision_models.py download it)", id, err)
	}
	return dir
}

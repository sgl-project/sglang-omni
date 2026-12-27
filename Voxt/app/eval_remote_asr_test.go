package main

// Cross-provider remote ASR evaluation suite (Soniox, OpenAI, Aliyun/Qwen, Custom).
//
// Runs Voxt's 29 real audio clips (testdata/eval/clips.json: zh-plain, zh-filler,
// en, mix code-switching, dict, dict2) against any remote streaming or file ASR
// provider and reports per-category error rates, dictionary hotword recall, and
// stop-to-final latency.
//
// Usage:
//
//	VOXT_EVAL_ASR=1 VOXT_EVAL_ASR_PROVIDER=soniox SONIOX_API_KEY=... \
//	  go test -count=1 -timeout 15m -run TestEvalRemoteASR -v .
//
// Optional environment variables:
//   - VOXT_EVAL_ASR_PROVIDER=soniox|openai|aliyun|custom
//   - VOXT_EVAL_ASR_MODEL=... (override provider default model)
//   - VOXT_EVAL_ASR_ENDPOINT=... (override provider default URL)
//   - VOXT_EVAL_ASR_API_KEY=... (explicit key; never logged)
//   - VOXT_EVAL_ASR_MODE=stream|file (default: stream when supported, else file)
//   - VOXT_EVAL_ASR_PACED=1 (pace streaming chunks at 1x real-time instead of fast burst)
//   - VOXT_EVAL_ONLY=mix-1,dict-1,... (comma-separated clip IDs)
//   - VOXT_EVAL_QUICK=1 (run 1 representative clip per set)
import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/aliyun"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/openai"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/soniox"
	"github.com/sgl-project/sglang-omni/Voxt/internal/eval"
)

func TestRemoteASREvalHarnessContract(t *testing.T) {
	set, err := eval.Load(filepath.Join("testdata", "eval"), true)
	if err != nil {
		t.Fatalf("eval.Load: %v", err)
	}
	if len(set.Clips) < 20 {
		t.Fatalf("expected >=20 audio eval clips, got %d", len(set.Clips))
	}
	// Verify Soniox client constructs cleanly with default endpoint and model.
	c, err := soniox.New(asr.Config{Key: "contract-check-key"})
	if err != nil {
		t.Fatalf("soniox.New: %v", err)
	}
	if c.Model() != soniox.DefaultModel || !c.Caps().Stream || !c.Caps().Hints {
		t.Fatalf("unexpected soniox defaults: model=%s caps=%+v", c.Model(), c.Caps())
	}
}

func resolveRemoteASRProvider() (name, model string, provider asr.Provider, err error) {
	p := strings.ToLower(strings.TrimSpace(os.Getenv("VOXT_EVAL_ASR_PROVIDER")))
	model = strings.TrimSpace(os.Getenv("VOXT_EVAL_ASR_MODEL"))
	endpoint := strings.TrimSpace(os.Getenv("VOXT_EVAL_ASR_ENDPOINT"))
	explicitKey := strings.TrimSpace(os.Getenv("VOXT_EVAL_ASR_API_KEY"))

	if p == "" {
		switch {
		case os.Getenv("SONIOX_API_KEY") != "":
			p = "soniox"
		case os.Getenv("DASHSCOPE_API_KEY") != "":
			p = "aliyun"
		case os.Getenv("OPENAI_API_KEY") != "":
			p = "openai"
		case endpoint != "" && explicitKey != "":
			p = "custom"
		default:
			return "", "", nil, fmt.Errorf("set VOXT_EVAL_ASR_PROVIDER and API key (SONIOX_API_KEY / DASHSCOPE_API_KEY / OPENAI_API_KEY / VOXT_EVAL_ASR_API_KEY)")
		}
	}

	pickKey := func(envName string) string {
		if explicitKey != "" {
			return explicitKey
		}
		return strings.TrimSpace(os.Getenv(envName))
	}

	switch p {
	case "soniox":
		c, err := soniox.New(asr.Config{Key: pickKey("SONIOX_API_KEY"), Model: model, Endpoint: endpoint})
		if err != nil {
			return "", "", nil, err
		}
		return "soniox", c.Model(), c, nil
	case "aliyun":
		if model == "" {
			model = "qwen3-asr-flash-realtime"
		}
		c, err := aliyun.New(asr.Config{Key: pickKey("DASHSCOPE_API_KEY"), Model: model, Endpoint: endpoint})
		if err != nil {
			return "", "", nil, err
		}
		return "aliyun", c.Model(), c, nil
	case "openai":
		c, err := openai.New(asr.Config{Key: pickKey("OPENAI_API_KEY"), Model: model, Endpoint: endpoint})
		if err != nil {
			return "", "", nil, err
		}
		if model == "" {
			model = openai.DefaultModel
		}
		return "openai", model, c, nil
	case "custom":
		if endpoint == "" || model == "" {
			return "", "", nil, fmt.Errorf("custom ASR requires VOXT_EVAL_ASR_ENDPOINT and VOXT_EVAL_ASR_MODEL")
		}
		c, err := openai.New(asr.Config{Key: explicitKey, Model: model, Endpoint: endpoint})
		if err != nil {
			return "", "", nil, err
		}
		c.Basic = true
		return "custom", model, c, nil
	default:
		return "", "", nil, fmt.Errorf("unsupported VOXT_EVAL_ASR_PROVIDER=%q", p)
	}
}

func runStreamClip(ctx context.Context, st asr.Streamer, c eval.Clip, lang string, hints []string, paced bool) (text string, firstPartial, stopToFinal time.Duration, err error) {
	ctx, cancel := context.WithTimeout(ctx, 60*time.Second)
	defer cancel()
	s, err := st.Open(ctx, asr.StreamRequest{SampleRate: asr.SampleRate, Lang: lang, Hints: hints})
	if err != nil {
		return "", 0, 0, err
	}
	defer s.Close()

	var firstAt, finalAt time.Time
	done := make(chan error, 1)
	go func() {
		for ev := range s.Events() {
			switch ev.Kind {
			case asr.EventPartial:
				if firstAt.IsZero() {
					firstAt = time.Now()
				}
			case asr.EventFinal:
				finalAt = time.Now()
				text = ev.Text
				done <- nil
				return
			case asr.EventError:
				done <- ev.Err
				return
			}
		}
		done <- fmt.Errorf("stream ended without EventFinal")
	}()

	const chunk = asr.SampleRate / 10 * 2 // 100 ms
	interval := 15 * time.Millisecond
	if paced {
		interval = 100 * time.Millisecond
	}
	pace := time.NewTicker(interval)
	defer pace.Stop()
	start := time.Now()
	for off := 0; off < len(c.PCM); off += chunk {
		if err := s.Send(c.PCM[off:min(off+chunk, len(c.PCM))]); err != nil {
			return "", 0, 0, err
		}
		<-pace.C
	}
	finishAt := time.Now()
	if err := s.Finish(); err != nil {
		return "", 0, 0, err
	}
	if err := <-done; err != nil {
		return "", 0, 0, err
	}
	if !firstAt.IsZero() {
		firstPartial = firstAt.Sub(start)
	}
	if !finalAt.IsZero() {
		stopToFinal = finalAt.Sub(finishAt)
	}
	return text, firstPartial, stopToFinal, nil
}

func TestEvalRemoteASR(t *testing.T) {
	if os.Getenv("VOXT_EVAL_ASR") != "1" {
		t.Skip("set VOXT_EVAL_ASR=1 to benchmark remote ASR providers on the 29-clip real audio suite")
	}
	provName, modelName, prov, err := resolveRemoteASRProvider()
	if err != nil {
		t.Fatalf("resolveRemoteASRProvider: %v", err)
	}
	set, err := eval.Load(filepath.Join("testdata", "eval"), true)
	if err != nil {
		t.Fatalf("eval.Load: %v", err)
	}

	onlyRaw := strings.TrimSpace(os.Getenv("VOXT_EVAL_ONLY"))
	var only []string
	if onlyRaw != "" {
		only = strings.Split(onlyRaw, ",")
	}
	quick := os.Getenv("VOXT_EVAL_QUICK") == "1"
	paced := os.Getenv("VOXT_EVAL_ASR_PACED") == "1"
	wantMode := strings.ToLower(strings.TrimSpace(os.Getenv("VOXT_EVAL_ASR_MODE")))

	streamer, canStream := prov.(asr.Streamer)
	filer, canFile := prov.(asr.FileTranscriber)
	useStream := canStream && prov.Caps().Stream && (wantMode == "" || wantMode == "stream")
	if wantMode == "file" && canFile {
		useStream = false
	}
	if !useStream && !canFile {
		t.Fatalf("provider %s cannot run in mode=%q (caps=%+v)", provName, wantMode, prov.Caps())
	}

	seenSets := map[string]bool{}
	var clips []eval.Clip
	for _, c := range set.Clips {
		if len(only) > 0 && !slices.Contains(only, c.ID) {
			continue
		}
		if quick {
			if seenSets[c.Set] {
				continue
			}
			seenSets[c.Set] = true
		}
		clips = append(clips, c)
	}

	tb := &table{head: []string{"clip", "set", "err%", "stop_ms", "terms", "got"}}
	bySet := map[string]eval.Score{}
	var overall eval.Score
	var latencies []time.Duration
	var termsHit, termsTotal int
	var errCount int

	for _, c := range clips {
		lang := c.Lang
		if c.Set == "mix" {
			lang = "" // let model code-switch freely
		}
		var got string
		var stopLat time.Duration
		var runErr error

		if useStream {
			got, _, stopLat, runErr = runStreamClip(context.Background(), streamer, c, lang, set.Dictionary, paced)
		} else {
			t0 := time.Now()
			ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
			res, ferr := filer.Transcribe(ctx, asr.FileRequest{
				Audio:      c.PCM,
				Format:     "pcm",
				SampleRate: asr.SampleRate,
				Lang:       lang,
				Hints:      set.Dictionary,
			})
			stopLat = time.Since(t0)
			cancel()
			got, runErr = res.Text, ferr
		}

		if runErr != nil {
			errCount++
			tb.add(c.ID, c.Set, "ERR", stopLat.Milliseconds(), "-", runErr.Error())
			continue
		}
		sc := eval.Compare(c.Text, got)
		overall = overall.Add(sc)
		bySet[c.Set] = bySet[c.Set].Add(sc)
		latencies = append(latencies, stopLat)

		termStr := "-"
		if len(c.Terms) > 0 {
			hit := len(eval.TermsFound(c.Terms, got))
			termsHit += hit
			termsTotal += len(c.Terms)
			termStr = fmt.Sprintf("%d/%d", hit, len(c.Terms))
		}
		preview := got
		if r := []rune(preview); len(r) > 42 {
			preview = string(r[:42]) + "…"
		}
		tb.add(c.ID, c.Set, fmt.Sprintf("%.1f%%", sc.Rate()*100), stopLat.Milliseconds(), termStr, preview)
	}

	sort.Slice(latencies, func(i, j int) bool { return latencies[i] < latencies[j] })
	var p50, p95 int64
	if len(latencies) > 0 {
		p50 = latencies[len(latencies)/2].Milliseconds()
		p95 = latencies[min(len(latencies)-1, (len(latencies)*95)/100)].Milliseconds()
	}

	var setLines []string
	var keys []string
	for k := range bySet {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		s := bySet[k]
		setLines = append(setLines, fmt.Sprintf("%s=%.1f%%", k, s.Rate()*100))
	}

	modeStr := "file"
	if useStream {
		modeStr = "stream"
	}
	t.Logf("\nRemote ASR Eval Summary (provider=%s model=%s mode=%s clips=%d errors=%d):\n  Overall Error Rate : %.1f%% (%s)\n  Dictionary Terms   : %d/%d\n  Stop-to-Final      : p50=%dms p95=%dms\n%s",
		provName, modelName, modeStr, len(clips), errCount,
		overall.Rate()*100, strings.Join(setLines, " | "),
		termsHit, termsTotal,
		p50, p95,
		tb.String())
}

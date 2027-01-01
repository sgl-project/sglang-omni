package omni

import (
	"cmp"
	"context"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

// ASR is a curated speech model on the runtime: an asr.FileTranscriber
// and an asr.Streamer. It is cheap: the model's server starts on first
// use (or Warm) and is shared by every ASR of the same model.
type ASR struct {
	rt    *Runtime
	spec  Spec
	dir   string
	draft string // the speculative draft's folder, "" none (WithDraft)
	vad   *VAD   // the voice activity model beside it, nil for none
}

var (
	_ asr.FileTranscriber = (*ASR)(nil)
	_ asr.Streamer        = (*ASR)(nil)
	_ asr.Diarizer        = (*ASR)(nil)
)

// NewASR is speech model modelID (ASRAccurate, ASRFast, …), installed in
// modelDir (its config.json, weights and tokenizer), on rt. It checks the
// id and that the directory exists; nothing starts yet.
func NewASR(rt *Runtime, modelID, modelDir string) (*ASR, error) {
	spec, ok := Lookup(modelID)
	if !ok || spec.ASR == nil {
		return nil, &asr.Error{Kind: asr.KindConfig, Provider: Provider, Detail: fmt.Sprintf("%q is not a speech model", modelID)}
	}
	if err := checkDir(modelDir); err != nil {
		return nil, err
	}
	return &ASR{rt: rt, spec: spec, dir: modelDir}, nil
}

func checkDir(dir string) error {
	if fi, err := os.Stat(dir); err != nil || !fi.IsDir() {
		return &asr.Error{Kind: asr.KindConfig, Provider: Provider, Detail: "the model's folder is missing: " + dir, Err: err}
	}
	return nil
}

// WithDraft is a copy of a whose server verifies the speculative draft
// installed in dir (--draft-model-path), decoding several tokens a step.
// An empty dir disables it. Changing the draft restarts the model (Runtime.acquire).
func (a *ASR) WithDraft(dir string) *ASR {
	c := *a
	c.draft = dir
	return &c
}

// WithInstruction is a copy of a whose requests and live sessions carry
// instruction as the prompt instead of the model's own Instruction: the
// evals run a model that takes no context at another of its tasks
// (MOSS's diarization, "" for the server's built-in task). A model with
// a context ignores it (its prompt is the request's).
func (a *ASR) WithInstruction(instruction string) *ASR {
	c := *a
	c.spec = a.spec.clone()
	c.spec.ASR.Instruction = instruction
	return &c
}

// WithVAD is a copy of a that comes with v, Silero (nil: none), for the
// session's speech detection (VAD, local.VoiceActivity).
func (a *ASR) WithVAD(v *VAD) *ASR {
	c := *a
	c.vad = v
	return &c
}

// Pieces is the incremental Final's policy (ASRTuning's PiecesAfter,
// PieceMin, PieceSeconds and PieceMax): After 0 never cuts.
type Pieces struct {
	After, Min, Target, Max time.Duration
}

// WithPieces is a copy of a whose live sessions are recognised in pieces
// as p says (zero fields keep the model's), the eval's and tests' switch;
// p.After < 0: never.
func (a *ASR) WithPieces(p Pieces) *ASR {
	c := *a
	c.spec = a.spec.clone()
	t := c.spec.ASR
	set := func(d *time.Duration, v time.Duration) {
		if v != 0 {
			*d = v
		}
	}
	set(&t.PiecesAfter, p.After)
	set(&t.PieceMin, p.Min)
	set(&t.PieceSeconds, p.Target)
	set(&t.PieceMax, p.Max)
	if t.PiecesAfter < 0 {
		t.PiecesAfter = 0
	}
	return &c
}

// tuned is a with the user's pieces policy (asr.PieceTuning's After, Min,
// Max and PauseMin; zero keeps the model's, and a range upside down the
// model's range).
func (a *ASR) tuned(p asr.PieceTuning) *ASR {
	if p == (asr.PieceTuning{}) {
		return a
	}
	c := a.WithPieces(Pieces{After: p.After, Min: p.Min, Max: p.Max})
	if t := c.spec.ASR; t.PieceMin >= t.PieceMax {
		t.PieceMin, t.PieceMax = a.spec.ASR.PieceMin, a.spec.ASR.PieceMax
	}
	if p.PauseMin > 0 {
		c.spec.ASR.PauseMin = p.PauseMin
	}
	return c
}

// Pieces is the policy a live session longer than PiecesAfter is cut
// with, p applied as a stream's PieceTuning is (asr.PieceCutter).
func (a *ASR) Pieces(p asr.PieceTuning) (asr.Pieces, bool) {
	t := a.tuned(p).spec.ASR
	return asr.Pieces{Min: t.PieceMin, Max: t.PieceMax, PauseMin: t.PauseMin, Window: t.CutWindow}, t.PiecesAfter > 0
}

// VAD is the voice activity model that comes with it, nil for none.
func (a *ASR) VAD() vad.Model {
	if a.vad == nil {
		return nil
	}
	return a.vad
}

// Spec is the model's.
func (a *ASR) Spec() Spec { return a.spec.clone() }

// Warm starts the model's server in the background (a session starting:
// the model loads while the user speaks).
func (a *ASR) Warm() { a.rt.Warm(a.spec, a.dir, a.draft) }

// Load is Warm that waits, and says why the model does not load. Another model that
// took its place meanwhile is no failure.
func (a *ASR) Load(ctx context.Context) error {
	s, err := a.rt.serverFor(a.spec, a.dir, a.draft)
	if err != nil {
		return err
	}
	if err := s.load(ctx); err != nil && !s.isRetired() {
		return err
	}
	return nil
}

// Hold keeps this model's server loaded until release (meeting capture).
func (a *ASR) Hold(ctx context.Context) (func(), error) {
	return a.rt.Hold(ctx, HoldTarget{Spec: a.spec, Dir: a.dir, Draft: a.draft})
}

// Caps: it streams (a live preview, then the Final) and transcribes
// files; a model with a context takes hints (the context bias) and a
// prompt.
func (a *ASR) Caps() asr.Caps {
	context := a.spec.ASR.ContextTerms > 0
	return asr.Caps{Stream: true, File: true, Prompt: context, Hints: context, Start: a.rt.cfg.StartTimeout}
}

// keepingSilence is a copy for a caller that explicitly disabled voice
// activity gating (KeepSilence): Whisper's SpeechOnly and Qwen3-ASR's
// SkipSpeechFree are off. MOSS keeps its built-in SpeechOnly gate
// regardless, matching main.
func (a *ASR) keepingSilence() *ASR {
	c := *a
	c.spec = a.spec.clone()
	c.spec.ASR.SkipSpeechFree = false
	if a.spec.Kind == kindWhisper {
		c.spec.ASR.SpeechOnly = false
	}
	return &c
}

// Transcribe is a Final over a whole recording.
func (a *ASR) Transcribe(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	if req.KeepSilence {
		a = a.keepingSilence()
	}
	pcm, err := filePCM(req)
	if err != nil {
		return asr.Result{}, err
	}
	l, err := a.rt.acquire(ctx, a.spec, a.dir, a.draft)
	if err != nil {
		return asr.Result{}, err
	}
	defer l.release()
	start := time.Now()
	text, language, err := a.final(ctx, l, pcm, a.spec.languageHint(req.Lang), a.finalBias(a.spec.ASR.contextBias(req.Hints, req.Prompt)), prior{keepSilence: req.Utterance})
	if err != nil {
		return asr.Result{}, err
	}
	return asr.Result{Text: text, Lang: language, Duration: asr.Duration(pcm, sampleRate), Model: a.spec.ID, Latency: time.Since(start)}, nil
}

// Diarize transcribes a whole recording with MOSS's default speaker prompt.
// One request keeps speaker identities stable across Voxt's usual Final chunks.
func (a *ASR) Diarize(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	if a.spec.Kind != kindMoss {
		return asr.Result{}, &asr.Error{Kind: asr.KindConfig, Provider: Provider, Detail: "speaker diarization needs MOSS-Transcribe-Diarize"}
	}
	pcm, err := filePCM(req)
	if err != nil {
		return asr.Result{}, err
	}
	l, err := a.rt.acquire(ctx, a.spec, a.dir, a.draft)
	if err != nil {
		return asr.Result{}, err
	}
	defer l.release()
	start := time.Now()
	if a.noSpeech(ctx, pcm) {
		return asr.Result{Duration: asr.Duration(pcm, sampleRate), Model: a.spec.ID, Latency: time.Since(start)}, nil
	}
	b := a.spec.ASR.contextBias(req.Hints, req.Prompt)
	b.context = req.Prompt
	r, err := transcribe(ctx, l, finalRequest{pcm: pcm, language: a.spec.languageHint(req.Lang), context: a.finalBias(b).context, layout: a.spec.ASR.AudioLayout}, a.rt.cfg.StallTimeout)
	if err != nil {
		return asr.Result{}, err
	}
	// The tags are in the segments' times and speakers; a text the server
	// could not split into segments still carries them.
	res := asr.Result{Text: stripTags(r.text), Lang: r.language, Duration: asr.Duration(pcm, sampleRate), Model: a.spec.ID, Latency: time.Since(start)}
	for _, seg := range r.segments {
		res.Segments = append(res.Segments, asr.SpeakerSegment{
			Start: time.Duration(seg.Start * float64(time.Second)), End: time.Duration(seg.End * float64(time.Second)),
			Speaker: seg.Speaker, Text: stripTags(seg.Text),
		})
	}
	if res.Text == "" {
		// Timestamps and speaker labels alone, up to the budget or until the
		// server stops the loop: MOSS counts them over sound that is not
		// speech (a notification chime in an otherwise silent track).
		// Nothing was said, at any length of piece.
		return asr.Result{Duration: res.Duration, Model: res.Model, Latency: res.Latency}, nil
	}
	if r.length { // with what it wrote before the budget ended it
		return res, &asr.Error{Kind: asr.KindServer, Provider: Provider, Code: asr.CodeTokenLimit, Detail: "speaker diarization reached the token limit", Retryable: true}
	}
	return res, nil
}

// filePCM is a request's audio as PCM16 mono at 16 kHz.
func filePCM(req asr.FileRequest) ([]byte, error) {
	switch req.Format {
	case "wav":
		pcm, rate, ch, err := asr.ReadWAV(req.Audio)
		if err != nil {
			return nil, &asr.Error{Kind: asr.KindAudio, Provider: Provider, Detail: err.Error()}
		}
		if rate != sampleRate || ch != 1 {
			return nil, &asr.Error{Kind: asr.KindAudio, Provider: Provider, Detail: fmt.Sprintf("audio must be 16 kHz mono, not %d Hz × %d", rate, ch)}
		}
		return pcm, nil
	case "pcm", "":
		if req.SampleRate != 0 && req.SampleRate != sampleRate {
			return nil, &asr.Error{Kind: asr.KindAudio, Provider: Provider, Detail: fmt.Sprintf("audio must be 16 kHz, not %d Hz", req.SampleRate)}
		}
		return req.Audio, nil
	}
	return nil, &asr.Error{Kind: asr.KindAudio, Provider: Provider, Detail: "unknown audio format " + req.Format}
}

// finalBias adds MOSS's hotwords only to post-stop Finals, keeping them out
// of live and intermediate previews.
func (a *ASR) finalBias(b bias) bias {
	if len(b.hotwords) > 0 {
		if b.context == "" {
			b.context = mossDiarizePrompt
		}
		b.context += " Hotwords: " + strings.Join(b.hotwords, ", ")
	}
	return b
}

// final transcribes quiet-cut chunks in order, each with the token budget
// of its own audio, and each Whisper window with MaxTokens. One budget for
// all the chunks ran out in a long recording, and the rest of it was left
// out without an error. Every chunk gets the hint language; without one
// Qwen3-ASR detects each chunk's own (a detected language as its next hint
// makes it translate speech in another language, wall 179), and Whisper
// keeps the first detected one (pinsDetected). It returns the hint, else
// the first detected language. known is of the recording's start: the
// chunks after the first have no part of it.
func (a *ASR) final(ctx context.Context, l *lease, pcm []byte, language string, b bias, known prior) (string, string, error) {
	keepSilence := known.keepSilence
	t := a.spec.ASR
	batchWhisper := a.spec.Kind == kindWhisper && a.draft == ""
	chunks := t.splitChunks(pcm)
	if a.spec.Kind == kindWhisper {
		chunks = trimWhisperSilenceTail(chunks)
	}
	speechFiltered := false
	if batchWhisper && a.spec.ASR.SpeechOnly && a.vad != nil {
		var err error
		chunks, err = a.filterSpeechChunks(ctx, chunks)
		if err != nil {
			return "", "", err
		}
		if len(chunks) == 0 {
			return "", language, nil
		}
		speechFiltered = true
	}
	if len(chunks) > 1 {
		known.text = "" // the text is of all the chunks: none of them is all of it
		known.guessAutoLanguage = false
		known.heard = false
	}
	var parts []string
	firstDetected := ""
	for len(chunks) > 0 {
		if batchWhisper {
			batchPCM, chunkWindows := packWhisperChunks(chunks)
			if len(chunkWindows) > 1 {
				req := finalRequest{pcm: batchPCM, language: language, maxTokens: t.MaxTokens}
				texts, detected, err := a.transcribeWhisperBatch(ctx, l, req, chunkWindows)
				if err != nil {
					return "", "", err
				}
				if texts != nil {
					parts = append(parts, texts...)
					firstDetected = cmp.Or(firstDetected, detected)
					if a.pinsDetected() {
						language = cmp.Or(language, detected)
					}
					chunks = chunks[len(chunkWindows):]
					continue
				}
				// A mismatched older runtime cannot split this first batch;
				// redo it per chunk and avoid batching the remaining chunks.
				batchWhisper = false
			}
		}
		c := chunks[0]
		chunks = chunks[1:]
		start := known
		known = prior{}
		if (t.SkipSpeechFree || keepSilence) && !start.heard && a.speechFree(ctx, c.pcm) {
			if !keepSilence {
				continue
			}
			language = ""
			b.context, b.terms = "", nil
		} else if (t.SkipSpeechFree || keepSilence) && !start.heard && a.stricterSpeechFree(ctx, c.pcm) {
			language = ""
			b.context, b.terms = "", nil
		}
		requestID := nextOfflineRequestID()
		chunkPCM := c.pcm
		if !speechFiltered {
			var ok bool
			chunkPCM, ok = a.speechOnlyTimed(ctx, requestID, c.pcm)
			if !ok {
				continue
			}
		}
		req := finalRequest{pcm: chunkPCM, language: language, context: a.contextFor(b.context, chunkPCM), prompt: b.prompt,
			maxTokens: t.tokenBudget(asr.Duration(chunkPCM, sampleRate)), layout: t.AudioLayout, known: start,
			preview: start.early, independentChunks: a.wantsPlainText()}
		r, err := transcribeTimed(ctx, l, req, a.rt.cfg.StallTimeout, requestID)
		if err != nil {
			return "", "", err
		}
		text, trimErr := a.trimEcho(ctx, l, req, a.plainText(r.text), r.length, b.terms)
		if trimErr != nil {
			return "", "", trimErr
		}
		r.text = text
		firstDetected = cmp.Or(firstDetected, r.language)
		if a.pinsDetected() {
			language = cmp.Or(language, r.language)
		}
		parts = append(parts, r.text)
	}
	return joinParts(parts), cmp.Or(language, firstDetected), nil
}

// pinsDetected: without a hint, the first detected language is the hint of
// the recording's later requests. Not for Qwen3-ASR, which translates
// speech in another language into a hint (wall 179); Whisper keeps the
// pin, which steadies its per-window detection.
func (a *ASR) pinsDetected() bool { return a.spec.Kind != kindQwen3ASR }

// filterSpeechChunks runs Silero speech gating on each chunk before Whisper
// batching packs them, dropping non-speech chunks and compacting long pauses.
func (a *ASR) filterSpeechChunks(ctx context.Context, chunks []chunk) ([]chunk, error) {
	out := make([]chunk, 0, len(chunks))
	for _, c := range chunks {
		if err := ctx.Err(); err != nil {
			return nil, asr.NetError(ctx, Provider, err)
		}
		requestID := nextOfflineRequestID()
		pcm, ok := a.speechOnlyTimed(ctx, requestID, c.pcm)
		if !ok {
			continue
		}
		c.pcm = pcm
		out = append(out, c)
	}
	return out, nil
}

// transcribeWhisperBatch reassembles each quiet-cut chunk before joinParts
// joins the chunks. The runtime uses spaces between windows of one chunk.
func (a *ASR) transcribeWhisperBatch(ctx context.Context, l *lease, req finalRequest, chunkWindows []int) ([]string, string, error) {
	r, err := transcribe(ctx, l, req, a.rt.cfg.StallTimeout)
	if err != nil || r.windowTexts == nil {
		return nil, "", err
	}
	if len(r.windowTexts) != len(req.pcm)/whisperWindowBytes {
		return nil, "", &asr.Error{Kind: asr.KindProtocol, Provider: Provider, Detail: "the Whisper batch returned the wrong number of windows"}
	}
	parts := make([]string, 0, len(chunkWindows))
	for _, count := range chunkWindows {
		var windows []string
		for _, text := range r.windowTexts[:count] {
			if text != "" {
				windows = append(windows, text)
			}
		}
		parts = append(parts, strings.Join(windows, " "))
		r.windowTexts = r.windowTexts[count:]
	}
	return parts, r.language, nil
}

// Open starts a live session: partial text while audio comes in, then
// at Finish the Final over everything sent.
func (a *ASR) Open(ctx context.Context, req asr.StreamRequest) (asr.Stream, error) {
	if req.SampleRate != 0 && req.SampleRate != sampleRate {
		return nil, &asr.Error{Kind: asr.KindAudio, Provider: Provider, Detail: fmt.Sprintf("audio must be 16 kHz, not %d Hz", req.SampleRate)}
	}
	if req.KeepSilence {
		a = a.keepingSilence()
	}
	if a.spec.ASR.SpeechOnly && a.vad != nil {
		// Start Silero in parallel with the ASR server so live gating does not
		// pay a sequential cold start after the speech model loads.
		a.vad.Warm()
	}
	l, err := a.rt.acquire(ctx, a.spec, a.dir, a.draft)
	if err != nil {
		return nil, err
	}
	s, err := openLive(ctx, a, l, req)
	if err != nil {
		l.release()
		return nil, err
	}
	return s, nil
}

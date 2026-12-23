package meeting

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

const (
	vadWindowBatch  = 10 * time.Minute
	vadOverlapBatch = time.Second
)

// ErrFinalizeRetry means the final pass stopped mid-track; live segments stay.
var ErrFinalizeRetry = errors.New("meeting: final pass incomplete")

// FinalizePass reruns file-mode ASR on the archived tracks and replaces live segments (C1-3a).
func FinalizePass(ctx context.Context, cfg Config, mt store.Meeting, onProgress func(float64)) error {
	if cfg.Settings().NoFinalPass {
		return nil
	}
	mode := fromStoreMode(mt.Mode)
	sources := mode.Sources()
	if len(sources) == 0 {
		return nil
	}
	audioDir := filepath.Join(cfg.Dir, mt.Audio)
	var holdRelease func()
	if cfg.ModelHold != nil {
		holdRelease = cfg.ModelHold.Hold()
		defer func() {
			if holdRelease != nil {
				holdRelease()
			}
		}()
	}
	var first error
	start := time.Now()
	// Every track's speech first: the progress is the share of all of it
	// recognised, so a long track does not stand still at half and a
	// short one jump.
	live := cfg.livePieces
	if live != nil && live.meeting != mt.ID {
		live = nil
	}
	found := map[Source]*trackSpeech{}
	speechTotal := 0
	for _, src := range sources {
		ts, err := findTrackSpeech(ctx, cfg, audioDir, src, live)
		if err != nil {
			if first == nil {
				first = err
			}
			continue
		}
		found[src] = ts
		if ts != nil {
			speechTotal += ts.samples
		}
	}
	tookSpeech := time.Since(start)
	done := map[Source][]Segment{}
	base := 0.0
	for i, src := range sources {
		ts, ok := found[src]
		if !ok {
			continue // its error is first's
		}
		diarize := mode.Diarize() && !live.has(src)
		if src == SourceSystem && diarize && holdRelease != nil {
			// MTD cannot start until the selected speech model's hold lets its server stop.
			holdRelease()
			holdRelease = nil
		}
		share := 1 / float64(len(sources))
		if speechTotal > 0 {
			share = 0
			if ts != nil {
				share = float64(ts.samples) / float64(speechTotal)
			}
		}
		from := base
		base += share
		var speech []vad.Segment
		if ts != nil {
			speech = ts.speech
		}
		head, after := live.take(src, speech)
		segs, err := finalizeTrack(ctx, cfg, audioDir, src, ts, diarize, head, after, func(p float64) {
			if onProgress != nil {
				onProgress(from + p*share)
			}
		})
		if err != nil {
			if first == nil {
				first = err
			}
			continue
		}
		if segs != nil {
			done[src] = segs
			if i == 0 && len(sources) > 1 && cfg.correctOverlap != nil {
				// The first track's correction hides under the next
				// track's transcription; the text only loses whole
				// lines to echo dropping afterwards, never rewrites.
				cfg.correctOverlap.speculate(cfg, segs)
			}
		}
	}
	tookRecognise := time.Since(start) - tookSpeech
	// Speech from the speakers reaches the microphone too (#3982).
	mic, micOK := done[SourceMic]
	if sys, ok := done[SourceSystem]; ok && micOK {
		done[SourceMic] = dropEchoes(mic, sys)
	}
	for _, src := range sources {
		segs, ok := done[src]
		if !ok {
			continue
		}
		rows := make([]store.MeetingSegment, 0, len(segs))
		for _, s := range segs {
			rows = append(rows, segmentToStore(s, src))
		}
		if err := cfg.Store.ReplaceSegments(ctx, mt.Seq, toSegmentSource(src), rows); err != nil && first == nil {
			first = err
		}
	}
	if first != nil {
		_ = markFinalizeFailed(ctx, cfg, mt)
		return first
	}
	tookSave := time.Since(start) - tookSpeech - tookRecognise
	if err := applyAudioRetention(ctx, cfg, mt, mode, true); err != nil {
		return err
	}
	if cfg.Log != nil {
		cfg.Log(fmt.Sprintf("final pass: speech regions %v, recognition %v, echoes and save %v, audio kept or removed %v", tookSpeech.Round(time.Millisecond), tookRecognise.Round(time.Millisecond), tookSave.Round(time.Millisecond), (time.Since(start) - tookSpeech - tookRecognise - tookSave).Round(time.Millisecond)))
	}
	// A recording kept after a successful pass no longer expires, whatever
	// a failed pass set.
	mt.AudioUntil = time.Time{}
	if !cfg.Privacy().KeepAudio && !mode.KeepsAudio() {
		mt.Audio = ""
	}
	mt.Status = store.MeetingDone
	return cfg.Store.UpdateMeeting(ctx, mt)
}

// finalizeTrack transcribes one track's recording again where ts found speech;
// nil segments mean the track has nothing to replace (no file, or no
// audio). head is what its pieces recognised while it recorded, up to
// sample from: only the rest is recognised now.
func finalizeTrack(ctx context.Context, cfg Config, dir string, src Source, ts *trackSpeech, diarize bool, head []Segment, from int, onProgress func(float64)) ([]Segment, error) {
	if ts == nil {
		return nil, nil
	}
	pcm, rate, err := readTrackPCM(cfg, trackPath(dir, src))
	if err != nil {
		return nil, err
	}
	speech := ts.speech
	total := len(pcm) / 2
	if total == 0 {
		return nil, nil
	}
	chunkP := DefaultChunkParams()
	chunkP.Rate = rate
	if cfg.ASR != nil {
		ta, err := cfg.ASR(ctx, src)
		if err != nil {
			return nil, err
		}
		if ta.Caps.MaxDuration > 0 {
			chunkP.CapMaxDur = ta.Caps.MaxDuration
		}
		if ta.File == nil {
			return nil, fmt.Errorf("meeting: no file ASR for %s", src)
		}
		file, req := finalRequest(ta, rate)
		chunks := PlanChunks(speech, total, chunkP)
		if ta.Pieces.Max > 0 || from > 0 {
			chunks = planPieces(pcm, speech, from, ta.Pieces, chunkP)
		}
		if diarize && src == SourceSystem && cfg.Diarizer != nil {
			d, err := cfg.Diarizer(ctx)
			if err != nil {
				return nil, err
			}
			if d != nil {
				segs, err := diarizeTrack(ctx, src, scriptedDiarizer{d, ta.Script}, req, rate, pcm, speech, onProgress)
				if err != nil {
					return nil, err
				}
				if segs == nil {
					segs = []Segment{}
				}
				return segs, nil
			}
		}
		segs, err := transcribeChunks(ctx, src, file, req, rate, pcm, chunks, onProgress)
		if err != nil {
			return nil, err
		}
		if len(head) > 0 {
			segs = append(head, segs...)
		}
		if segs == nil {
			segs = []Segment{} // the track has audio but no words: still replace the live text
		}
		return segs, nil
	}
	return nil, fmt.Errorf("meeting: ASR not configured")
}

func transcribeChunks(ctx context.Context, src Source, ft asr.FileTranscriber, req asr.FileRequest, rate int, pcm []byte, chunks []Chunk, onProgress func(float64)) ([]Segment, error) {
	var out []Segment
	var prevText string
	// By audio, not by chunk: a short chunk is quick, a long one is not.
	all, recognised := 0, 0
	for _, ch := range chunks {
		all += ch.End - ch.Start
	}
	for i, ch := range chunks {
		if onProgress != nil && all > 0 {
			onProgress(float64(recognised) / float64(all))
		}
		req.Audio = pcm[ch.Start*2 : ch.End*2]
		if req.SampleRate == 0 {
			req.SampleRate = rate
		}
		res, err := ft.Transcribe(ctx, req)
		if err != nil {
			return out, fmt.Errorf("chunk %d: %w", i, err)
		}
		recognised += ch.End - ch.Start
		text := sanitizeSegmentText(res.Text, req, true)
		if i > 0 {
			text = DedupeOverlapText(prevText, text)
		}
		text = collapseLoops(text)
		prevText = text
		if text == "" {
			continue
		}
		start := time.Duration(ch.Start) * time.Second / time.Duration(rate)
		end := time.Duration(ch.End) * time.Second / time.Duration(rate)
		seg := Segment{
			ID: core.NewID(time.Now()), Source: src,
			Start: start, End: end, Text: text, Final: true,
		}
		out = append(out, seg)
	}
	if onProgress != nil {
		onProgress(1)
	}
	return out, nil
}

func segmentToStore(s Segment, src Source) store.MeetingSegment {
	sp := s.Speaker
	if src == SourceMic && sp == "" {
		sp = "me"
	}
	return store.MeetingSegment{
		Source: toSegmentSource(src), Speaker: sp,
		StartMS: s.Start.Milliseconds(), EndMS: s.End.Milliseconds(),
		Text: s.Text, Translation: s.Translation, Final: true,
	}
}

func speechRegions(ctx context.Context, pcm []byte, rate int, model vad.Model) ([]vad.Segment, error) {
	if rate <= 0 {
		rate = asr.SampleRate
	}
	samples := len(pcm) / 2
	win := int(vadWindowBatch.Seconds() * float64(rate))
	if model != nil && samples <= win {
		segs, err := model.Speech(ctx, pcm, rate)
		if err == nil {
			return segs, nil
		}
	}
	return batchedSpeechRegions(ctx, pcm, rate, model), nil
}

func batchedSpeechRegions(ctx context.Context, pcm []byte, rate int, model vad.Model) []vad.Segment {
	win := int(vadWindowBatch.Seconds() * float64(rate))
	ovl := int(vadOverlapBatch.Seconds() * float64(rate))
	samples := len(pcm) / 2
	var merged vad.Analysis
	for start := 0; start < samples; {
		end := min(start+win, samples)
		chunk := pcm[start*2 : end*2]
		var part vad.Analysis
		usedModel := false
		if model != nil {
			if segs, err := model.Speech(ctx, chunk, rate); err == nil {
				usedModel = true
				if len(segs) > 0 {
					energy := vad.Analyze(chunk, rate, vad.Defaults())
					part = vad.FromSegments(segs, end-start, energy)
				}
			}
		}
		if !usedModel {
			part = vad.Analyze(chunk, rate, vad.Defaults())
		}
		for i := range part.Segments {
			part.Segments[i].Start += start
			part.Segments[i].End += start
		}
		merged = vad.Merge(merged, part)
		if end >= samples {
			break
		}
		start = max(end-ovl, start+1)
	}
	return merged.Segments
}

func readTrackPCM(cfg Config, path string) ([]byte, int, error) {
	if filepath.Ext(path) == ".m4a" {
		if cfg.Decode == nil {
			return nil, 0, fmt.Errorf("meeting: cannot read %s", filepath.Base(path))
		}
		return cfg.Decode(path)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, 0, err
	}
	pcm, rate, ch, err := asr.ReadWAV(data)
	if err != nil {
		return nil, 0, err
	}
	if ch != 1 {
		return nil, 0, fmt.Errorf("meeting: want mono WAV")
	}
	return pcm, rate, nil
}

func markFinalizeFailed(ctx context.Context, cfg Config, mt store.Meeting) error {
	mode := fromStoreMode(mt.Mode)
	now := time.Now()
	if cfg.Now != nil {
		now = cfg.Now()
	}
	if !cfg.Privacy().KeepAudio && !mode.KeepsAudio() {
		mt.AudioUntil = now.Add(7 * 24 * time.Hour)
	}
	mt.Status = store.MeetingInterrupted
	return cfg.Store.UpdateMeeting(ctx, mt)
}

func applyAudioRetention(ctx context.Context, cfg Config, mt store.Meeting, mode Mode, success bool) error {
	keep := cfg.Privacy().KeepAudio || mode.KeepsAudio()
	// A meeting whose recording is gone has no folder of its own: joined
	// with "", cfg.Dir is the folder of every meeting's recordings.
	if !success || mt.Audio == "" {
		return nil
	}
	if keep {
		return nil // compressed once the meeting is done (compressKept)
	}
	_ = os.RemoveAll(filepath.Join(cfg.Dir, mt.Audio))
	mt.Audio = ""
	mt.AudioUntil = time.Time{}
	return cfg.Store.UpdateMeeting(ctx, mt)
}

package meeting

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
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
	prefs := cfg.Settings()
	if prefs.NoFinalPass {
		return nil
	}
	mode := fromStoreMode(mt.Mode)
	sources := mode.Sources()
	if len(sources) == 0 {
		return nil
	}
	current, previous, err := cfg.Store.Meeting(ctx, mt.ID)
	if err != nil {
		return err
	}
	if cfg.keepLive { // the live transcript is the final one: the meeting is only filed
		if err := (voicePass{}).save(ctx, cfg, current, previous, nil); err != nil {
			return errors.Join(err, cfg.Store.InterruptMatching(ctx, current, retryAudioUntil(cfg, current)))
		}
		return applyAudioRetention(ctx, cfg, current, mode)
	}
	live := cfg.livePieces
	if live != nil && live.meeting != mt.ID {
		live = nil
	}
	var kept []Segment
	// A meeting can end in subtitles after earlier rows have acquired names; a merged one keeps them through live.take.
	if cfg.preserveLiveSpeakers && slices.Contains(sources, SourceSystem) && !live.isMerged() {
		kept = labeledSystemTrack(previous)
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
	mtdReady := mode.Diarize() && prefs.Speakers && cfg.Diarizer != nil && (cfg.DiarizerReady == nil || cfg.DiarizerReady())
	names := speakerNames(current.Speakers)
	var voices voicePass
	// Never infer a different identity for a named transcript or overwrite
	// confirmed live labels. Snapshot permission before starting recognition.
	if mtdReady && kept == nil && len(names) == 0 && !live.has(SourceSystem) && cfg.VoiceModel != nil {
		voices.model = cfg.VoiceModel()
	}
	found := map[Source]*trackSpeech{}
	speechTotal := 0
	for _, src := range sources {
		pieces := live
		if src == SourceSystem && kept != nil {
			// A cached piece can span gaps in the captions actually saved.
			pieces = nil
		}
		ts, err := findTrackSpeech(ctx, cfg, audioDir, src, pieces)
		if err != nil {
			if first == nil {
				first = err
			}
			continue
		}
		found[src] = ts
		if ts != nil {
			if src == SourceSystem {
				ts.kept = kept
			}
			speechTotal += ts.samples
		}
	}
	tookSpeech := time.Since(start)
	done := map[Source][]Segment{}
	heads := map[Source]int{} // lines per track taken from live pieces
	base := 0.0
	for i, src := range sources {
		ts, ok := found[src]
		if !ok {
			continue // its error is first's
		}
		diarize := mode.Diarize() && !live.has(src)
		if src == SourceSystem && kept != nil {
			diarize = diarize && mtdReady
		}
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
		var head []Segment
		var after int
		if src != SourceSystem || kept == nil {
			head, after = live.take(src, speech)
		}
		heads[src] = len(head)
		segs, err := finalizeTrack(ctx, cfg, audioDir, src, ts, diarize, head, after, &voices, func(p float64) {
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
	// Speaker output leaks into the microphone (#3982); a merged meeting's live mic lines are not echoes.
	mic, micOK := done[SourceMic]
	sys := done[SourceSystem]
	if kept != nil {
		keepLiveSpeakers(sys, SourceSystem, previous, names)
		voices.liveLabels = missingSpeakerLabels(previous, sys)
		done[SourceSystem] = uncoveredTurns(kept, sys)
		sys = append(kept, done[SourceSystem]...)
		// Echo detection compares consecutive words, including across restored turns.
		slices.SortStableFunc(sys, bySegmentStart)
	}
	if !live.isMerged() {
		clear(heads) // only a merged meeting's live lines keep the stream's speakers
	}
	voices.head = heads[SourceSystem]
	if micOK && len(sys) > 0 {
		n := min(heads[SourceMic], len(mic))
		done[SourceMic] = append(mic[:n:n], dropEchoes(mic[n:], sys)...)
	}
	if first == nil {
		first = voices.save(ctx, cfg, current, previous, done)
	}
	if first != nil {
		// A failed track invalidates the whole proposal, including the mic.
		return errors.Join(first, cfg.Store.InterruptMatching(ctx, current, retryAudioUntil(cfg, current)))
	}
	tookSave := time.Since(start) - tookSpeech - tookRecognise
	if err := applyAudioRetention(ctx, cfg, current, mode); err != nil {
		return err
	}
	if cfg.Log != nil {
		cfg.Log(fmt.Sprintf("final pass: speech regions %v, recognition %v, echoes and save %v, audio kept or removed %v", tookSpeech.Round(time.Millisecond), tookRecognise.Round(time.Millisecond), tookSave.Round(time.Millisecond), (time.Since(start) - tookSpeech - tookRecognise - tookSave).Round(time.Millisecond)))
	}
	return nil
}

// finalizeTrack transcribes one track's recording again where ts found speech;
// nil segments mean the track has nothing to replace (no file, or no
// audio). head is what its pieces recognised while it recorded, up to
// sample from: only the rest is recognised now.
func finalizeTrack(ctx context.Context, cfg Config, dir string, src Source, ts *trackSpeech, diarize bool, head []Segment, from int, voices *voicePass, onProgress func(float64)) ([]Segment, error) {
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
		if diarize && src == SourceSystem && cfg.Diarizer != nil {
			d, err := cfg.Diarizer(ctx)
			if err != nil {
				return nil, err
			}
			if d != nil {
				segs, err := diarizeTrack(ctx, src, scriptedDiarizer{d, ta.Script, ta.Spoken}, req, rate, pcm, speech, onProgress)
				if err != nil {
					return nil, err
				}
				if ts.kept != nil {
					return ts.recoverLiveGaps(ctx, segs, ta, pcm, chunkP, nil)
				}
				if segs == nil {
					segs = []Segment{}
				}
				if voices != nil && voices.model != nil && rate == asr.SampleRate {
					voices.labels, err = voices.model.match(ctx, segs, pcm)
					if err != nil && cfg.Warn != nil && voices.model.consent.Err() == nil {
						cfg.Warn("Voice matching failed. Kept the original speaker labels.")
					}
				}
				return segs, nil
			}
		}
		if ts.kept != nil {
			return ts.recoverLiveGaps(ctx, nil, ta, pcm, chunkP, onProgress)
		}
		chunks := PlanChunks(speech, total, chunkP)
		if ta.Pieces.Max > 0 || from > 0 {
			chunks = planPieces(pcm, speech, from, ta.Pieces, chunkP)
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

// diarizeChunkMax is how much of a track one MTD request covers: small
// enough that a dictation waits at most one request (the runtime lets it
// in between), and far from the native decoder's own 20-minute split.
const diarizeChunkMax = 2 * time.Minute

// mossPrompt is the instruction MOSS gets with no prompt of its own
// (moss_transcriber.cpp's kDefaultPrompt, repeated here: a prompt of ours
// replaces it, and the format must stay).
const mossPrompt = "Transcribe the audio into text. Start each segment with the start timestamp and speaker label ([S01], [S02], [S03], ...), write the corresponding spoken content, and end each segment with the ending timestamp to clearly mark the segment range."

// diarizeTrack transcribes the track with MTD in chunks, each request
// after the first carrying the last labeled lines, so a voice keeps its
// number across the boundaries (the native decoder starts its labels
// over per chunk).
func diarizeTrack(ctx context.Context, src Source, d asr.Diarizer, req asr.FileRequest, rate int, pcm []byte, speech []vad.Segment, onProgress func(float64)) ([]Segment, error) {
	p := DefaultChunkParams()
	p.Rate = rate
	p.MaxDur = diarizeChunkMax
	// Pack speech across pauses up to the chunk cap: with the plain-ASR
	// pause threshold every pause would start a new request, and the
	// fixed per-request cost would dominate a pause-rich track.
	p.PauseMin = diarizeChunkMax
	chunks := PlanChunks(speech, len(pcm)/2, p)
	var out []Segment
	var carry string
	var covered time.Duration // the earlier chunks returned audio up to here
	var prevText string       // the last emitted line, for the straddling one
	var tail []labeledLine    // the trailing emitted lines, for speaker anchors
	used := map[string]bool{}
	needTrim := false
	for i, ch := range chunks {
		if onProgress != nil {
			onProgress(float64(i) / float64(len(chunks)))
		}
		sub := req
		sub.Audio = pcm[ch.Start*2 : ch.End*2]
		sub.Prompt = mossPrompt
		if req.Prompt != "" {
			sub.Prompt += "\n" + req.Prompt
		}
		if carry != "" {
			sub.Prompt += "\nThis recording's earlier part ended with these labeled segments; the same voices keep their labels:\n" + carry
		}
		res, err := d.Diarize(ctx, sub)
		if err != nil {
			return nil, err
		}
		window := ch.mtdWindow(rate)
		// A hard cut starts this chunk inside audio the previous chunk
		// returned; the model numbers what it hears there over, and the
		// repeated lines anchor its numbers to the earlier ones.
		anchors := anchorSpeakers(res.Segments, window.start, covered, tail)
		separateSpeakerAnchors(res.Segments, anchors, used)
		tail = tail[:0] // Only adjacent requests share audio.
		marked := 0
		carry = ""
		for _, part := range res.Segments {
			text := sanitizeSegmentText(part.Text, req, false)
			if text == "" {
				continue
			}
			marked++
			start := window.start + max(part.Start, time.Duration(0))
			end := max(window.start+part.End, start)
			if end <= covered {
				continue // already returned with the previous chunk
			}
			if needTrim {
				text = DedupeOverlapText(prevText, text)
				if text == "" {
					continue
				}
			}
			text = collapseLoops(text)
			speaker := mtdSpeaker(part.Speaker)
			if anchored, ok := anchors[speaker]; ok {
				speaker = anchored
			}
			out = append(out, Segment{
				ID: core.NewID(time.Now()), Source: src, Speaker: speaker, mtdChunk: i, mtdAudio: window,
				Start: start, End: end, Text: text, Final: true,
			})
			prevText = text
			needTrim = false
			if speaker != "" {
				used[speaker] = true
				tail = append(tail, labeledLine{words: echoWords(text), speaker: speaker, start: start, end: end})
				if len(tail) > 8 {
					tail = tail[len(tail)-8:]
				}
				carry += "[" + mtdLabel(speaker) + "] " + text + "\n"
			}
		}
		if marked == 0 && strings.TrimSpace(res.Text) != "" {
			text := sanitizeSegmentText(res.Text, req, false)
			text = collapseLoops(text)
			if text != "" {
				out = append(out, Segment{ID: core.NewID(time.Now()), Source: src, Start: window.start, End: window.start + asr.Duration(sub.Audio, rate), Text: text, Final: true})
			}
		}
		if runes := []rune(carry); len(runes) > 300 { // the last lines, at most a screen
			carry = string(runes[len(runes)-300:])
		}
		covered = window.end
		needTrim = true
	}
	if onProgress != nil {
		onProgress(1)
	}
	return out, nil
}

// labeledLine uses recording time, not the current request's clock.
type labeledLine struct {
	words      []string
	speaker    string
	start, end time.Duration
}

// anchorSpeakers maps a chunk's labels to the earlier chunks' speakers.
// The model numbers the voices it hears from scratch, so a line it
// repeated from the previous chunk's audio (ending at or before covered)
// names the same voice under whatever number this chunk gave it.
func anchorSpeakers(parts []asr.SpeakerSegment, offset, covered time.Duration, tail []labeledLine) map[string]string {
	if offset >= covered || len(tail) == 0 {
		return nil
	}
	anchors := map[string]string{}
	for _, part := range parts {
		local := mtdSpeaker(part.Speaker)
		if local == "" || part.End <= max(0, part.Start) || part.End > covered-offset {
			continue
		}
		words := echoWords(part.Text)
		if len(words) < 2 {
			continue // a one-word line anchors nothing: too many voices say it
		}
		start, end := offset+max(0, part.Start), offset+part.End
		for _, line := range tail {
			// A common phrase elsewhere in the transcript is not a repeat.
			if min(end, line.end) <= max(start, line.start) {
				continue
			}
			if line.speaker == "" || len(line.words) < 2 || !sameWords(line.words, words) {
				continue
			}
			if prior, ok := anchors[local]; ok && prior != line.speaker {
				anchors[local] = "" // Conflicting repeats cannot identify this voice.
				break
			}
			anchors[local] = line.speaker
		}
	}
	return anchors
}

// sameWords says two lines match: equal, or the shorter a prefix of the
// longer (a cut can clip the repeated line).
func sameWords(a, b []string) bool {
	for i := 0; i < len(a) && i < len(b); i++ {
		if a[i] != b[i] {
			return false
		}
	}
	return true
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

func retryAudioUntil(cfg Config, mt store.Meeting) time.Time {
	mode := fromStoreMode(mt.Mode)
	now := time.Now()
	if cfg.Now != nil {
		now = cfg.Now()
	}
	if !cfg.Privacy().KeepAudio && !mode.KeepsAudio() {
		return now.Add(7 * 24 * time.Hour)
	}
	return mt.AudioUntil
}

func applyAudioRetention(ctx context.Context, cfg Config, mt store.Meeting, mode Mode) error {
	keep := cfg.Privacy().KeepAudio || mode.KeepsAudio()
	// A meeting whose recording is gone has no folder of its own: joined
	// with "", cfg.Dir is the folder of every meeting's recordings.
	if mt.Audio == "" {
		return nil
	}
	if keep {
		return nil // compressed once the meeting is done (compressKept)
	}
	if err := os.RemoveAll(filepath.Join(cfg.Dir, mt.Audio)); err != nil {
		return err
	}
	mt.Status = store.MeetingDone
	mt.Audio = ""
	mt.AudioUntil = time.Time{}
	return cfg.Store.UpdateMeeting(ctx, mt)
}

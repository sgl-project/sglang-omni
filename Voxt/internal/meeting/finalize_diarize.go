package meeting

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

// diarizeChunkMax is the standard MTD window and independent target: small
// enough that a dictation waits at most one request (the runtime lets it
// in between), and far from the native decoder's own 20-minute split.
const diarizeChunkMax = 2 * time.Minute

// Allow a turn to finish without blocking queued dictation indefinitely.
const independentGrace = 15 * time.Second

// diarizeChunkMin is the least audio, in seconds, a chunk is halved into
// when its answer ran past the token budget; a shorter one keeps its cut
// answer.
const diarizeChunkMin = 15

// mossPrompt is the instruction MOSS gets with no prompt of its own
// (moss_transcriber.cpp's kDefaultPrompt, repeated here: a prompt of ours
// replaces it, and the format must stay).
const mossPrompt = "Transcribe the audio into text. Start each segment with the start timestamp and speaker label ([S01], [S02], [S03], ...), write the corresponding spoken content, and end each segment with the ending timestamp to clearly mark the segment range."

// mossPromptTail keeps the previous window's last 300 characters without
// converting the entire transcript of that window to a rune slice.
func mossPromptTail(text string) string {
	const maxRunes = 300
	start := len(text)
	for n := 0; n < maxRunes && start > 0; n++ {
		_, size := utf8.DecodeLastRuneInString(text[:start])
		start -= size
	}
	return text[start:]
}

// Independent windows use overlap anchors and voice matching instead of prompt history.
func diarizeTrack(ctx context.Context, src Source, d asr.Diarizer, req asr.FileRequest, rate int, pcm []byte, speech []vad.Segment, independent bool, onProgress func(float64)) ([]Segment, error) {
	chunks := diarizeChunks(pcm, speech, rate, independent)
	var out []Segment
	var carry strings.Builder
	var covered time.Duration // the earlier chunks returned audio up to here
	var prevText string       // the last emitted line, for the straddling one
	var tail []labeledLine    // the trailing emitted lines, for speaker anchors
	used := map[string]bool{}
	needTrim := false
	for i := 0; i < len(chunks); i++ {
		ch := chunks[i]
		// By audio, not by chunk: a chunk split in two adds a chunk, which
		// must not move the progress back.
		if onProgress != nil {
			if all := chunks[len(chunks)-1].End - chunks[0].Start; all > 0 {
				onProgress(float64(ch.Start-chunks[0].Start) / float64(all))
			}
		}
		sub := req
		sub.Audio = pcm[ch.Start*2 : ch.End*2]
		sub.Prompt = mossPrompt
		if req.Prompt != "" {
			sub.Prompt += "\n" + req.Prompt
		}
		plain := sub.Prompt
		if carry.Len() > 0 {
			sub.Prompt += "\nThis recording's earlier part ended with these labeled segments; the same voices keep their labels:\n" + mossPromptTail(carry.String())
		}
		res, err := d.Diarize(ctx, sub)
		if err == nil && sub.Prompt != plain && unlabeled(res) {
			// 01-01: with the earlier lines in its prompt, MOSS wrote the
			// window as "[S01] text", without the timestamps that split an
			// answer into segments, so all of it came back as one line without
			// a speaker (the native CUDA runtime, with the lines quoted with or
			// without their timestamps). Asked without them it keeps its
			// format; the overlap anchors and voice matching still tie its
			// voices to the earlier ones.
			sub.Prompt = plain
			res, err = d.Diarize(ctx, sub)
		}
		var limit *asr.Error
		if errors.As(err, &limit) && limit.Code == asr.CodeTokenLimit && ch.End-ch.Start >= 2*diarizeChunkMin*rate {
			// The answer ran past its budget (a loop, or speech denser than
			// the budget allows for): its halves each get their own.
			mid := (ch.Start + ch.End) / 2
			overlap := 0
			if independent {
				minimum := diarizeChunkMin * rate
				lo, hi := max(ch.Start+minimum, mid-10*rate), min(ch.End-minimum, mid+10*rate)
				if at, ok := quietBoundary(pcm, speech, rate, lo, hi); ok {
					mid = at
				} else {
					// A token-limit retry can also land mid-word.
					overlap = rate / 2
				}
			}
			chunks = slices.Replace(chunks, i, i+1, Chunk{Start: ch.Start, End: mid + overlap}, Chunk{Start: mid - overlap, End: ch.End})
			i--
			continue
		}
		// A piece too short to halve keeps what the model wrote before the
		// cut (collapseLoops below takes a loop out): one piece must not
		// cost the meeting its whole transcript.
		if err != nil && (limit == nil || limit.Code != asr.CodeTokenLimit) {
			return nil, err
		}
		if sameLine(res.Segments) {
			// 12-20: over notification chimes the model wrote one invented
			// sentence 17 times, under two speakers. Nothing was said.
			res = asr.Result{}
		}
		window := ch.mtdWindow(rate)
		// A hard cut starts this chunk inside audio the previous chunk
		// returned; the model numbers what it hears there over, and the
		// repeated lines anchor its numbers to the earlier ones.
		anchors := anchorSpeakers(res.Segments, window.start, covered, tail)
		if independent && i > 0 {
			anchors = isolateWindowSpeakers(res.Segments, anchors, used)
		}
		separateSpeakerAnchors(res.Segments, anchors, used)
		tail = tail[:0] // Only adjacent requests share audio.
		// Audio overlap alone is not proof that the earlier decode
		// returned the words. Keep a short reply after its last line.
		firstNew := len(out)
		marked := 0
		carry.Reset()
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
				if !independent {
					text = DedupeOverlapText(prevText, text)
				} else if len(out) > 0 && start < covered && start < out[len(out)-1].End {
					prev := out[len(out)-1]
					if rest := trimIndependentOverlap(prev.Text, text); rest != text {
						text = rest
						start = max(start, min(prev.End, covered))
					}
				}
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
				if !independent && i+1 < len(chunks) {
					carry.WriteString("[" + mtdLabel(speaker) + "] " + text + "\n")
				}
			}
		}
		if marked == 0 && strings.TrimSpace(res.Text) != "" {
			text := sanitizeSegmentText(res.Text, req, false)
			text = collapseLoops(text)
			if text != "" {
				out = append(out, Segment{ID: core.NewID(time.Now()), Source: src, Start: window.start, End: window.start + asr.Duration(sub.Audio, rate), Text: text, Final: true})
			}
		}
		covered = window.end
		if independent {
			var lastEnd time.Duration
			for _, row := range out[firstNew:] {
				lastEnd = max(lastEnd, row.End)
			}
			covered = min(covered, lastEnd)
		}
		needTrim = true
	}
	if onProgress != nil {
		onProgress(1)
	}
	return out, nil
}

// unlabeled reports an answer with words but no speaker on any of them.
func unlabeled(res asr.Result) bool {
	for _, part := range res.Segments {
		if mtdSpeaker(part.Speaker) != "" {
			return false
		}
	}
	return strings.TrimSpace(res.Text) != "" || len(res.Segments) > 0
}

// trimIndependentOverlap handles unspaced Mandarin at a hard cut. Only
// compare exact runs of at least four Han characters in shared audio.
// Bound the search to a short phrase since the windows share about a second.
func trimIndependentOverlap(prev, next string) string {
	if rest := DedupeOverlapText(prev, next); rest != next {
		return rest
	}
	end := 0
	for i := 1; i <= 16 && end < len(next); i++ {
		r, n := utf8.DecodeRuneInString(next[end:])
		if !unicode.Is(unicode.Han, r) {
			break
		}
		end += n
	}
	for utf8.RuneCountInString(next[:end]) >= 4 {
		if strings.HasSuffix(prev, next[:end]) {
			return next[end:]
		}
		_, n := utf8.DecodeLastRuneInString(next[:end])
		end -= n
	}
	return next
}

// DiarizeFile transcribes a whole recording (PCM16 mono at
// asr.SampleRate) with speaker labels, for `Voxt transcribe --speakers`
// (internal/fileasr): diarizeTrack over the speech a Cutter hears.
func DiarizeFile(ctx context.Context, d asr.Diarizer, req asr.FileRequest, pcm []byte, onProgress func(float64)) ([]Segment, error) {
	var c Cutter
	var speech []vad.Segment
	samples := func(t time.Duration) int { return int(t * asr.SampleRate / time.Second) }
	note := func(us []Utterance) {
		for _, u := range us {
			speech = append(speech, vad.Segment{Start: samples(u.Start), End: samples(u.End)})
		}
	}
	const step = 60 * asr.SampleRate * 2 // a minute at a time: the cutter copies what it hears
	for off := 0; off < len(pcm); off += step {
		note(c.Push(pcm[off:min(off+step, len(pcm))]))
	}
	note(c.Flush())
	return diarizeTrack(ctx, SourceSystem, d, req, asr.SampleRate, pcm, speech, false, onProgress)
}

// DiarizeAudio runs the meeting 2-minute chunked diarizer with cross-chunk
// speaker anchoring over a single mono PCM16 track (no desktop store coupling).
// Uses pure-Go energy VAD when speech regions are not pre-computed.
func DiarizeAudio(ctx context.Context, d asr.Diarizer, req asr.FileRequest, rate int, pcm []byte) ([]Segment, error) {
	if d == nil {
		return nil, fmt.Errorf("meeting: no diarizer")
	}
	if rate <= 0 {
		rate = asr.SampleRate
	}
	if len(pcm) < 2 {
		return nil, nil
	}
	speech := vad.Analyze(pcm, rate, vad.Defaults()).Segments
	if len(speech) == 0 {
		// Still allow diarizer to inspect short/quiet audio without silently dropping it.
		speech = []vad.Segment{{Start: 0, End: len(pcm) / 2}}
	}
	req.Format = "pcm"
	req.SampleRate = rate
	return diarizeTrack(ctx, SourceMic, d, req, rate, pcm, speech, false, nil)
}

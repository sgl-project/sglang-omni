package meeting

import (
	"context"
	"errors"
	"slices"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

// diarizeChunkMax is how much of a track one MTD request covers: small
// enough that a dictation waits at most one request (the runtime lets it
// in between), and far from the native decoder's own 20-minute split.
const diarizeChunkMax = 2 * time.Minute

// diarizeChunkMin is the least audio, in seconds, a chunk is halved into
// when its answer ran past the token budget; a shorter one keeps its cut
// answer.
const diarizeChunkMin = 15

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
	for i := 0; i < len(chunks); i++ {
		ch := chunks[i]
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
		var limit *asr.Error
		if errors.As(err, &limit) && limit.Code == asr.CodeTokenLimit && ch.End-ch.Start >= 2*diarizeChunkMin*rate {
			// The answer ran past its budget (a loop, or speech denser than
			// the budget allows for): its halves each get their own.
			mid := (ch.Start + ch.End) / 2
			chunks = slices.Replace(chunks, i, i+1, Chunk{Start: ch.Start, End: mid}, Chunk{Start: mid, End: ch.End})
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
	return diarizeTrack(ctx, SourceSystem, d, req, asr.SampleRate, pcm, speech, onProgress)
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

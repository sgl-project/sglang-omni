package meeting

import (
	"context"
	"fmt"
	"strconv"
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
		offset := time.Duration(ch.Start) * time.Second / time.Duration(rate)
		// A hard cut starts this chunk inside audio the previous chunk
		// returned; the model numbers what it hears there over, and the
		// repeated lines anchor its numbers to the earlier ones.
		anchors := anchorSpeakers(res.Segments, offset, covered, tail)
		marked := 0
		carry = ""
		for _, part := range res.Segments {
			text := sanitizeSegmentText(part.Text, req, false)
			if text == "" {
				continue
			}
			marked++
			start := offset + max(part.Start, time.Duration(0))
			end := max(offset+part.End, start)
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
			if anchored, ok := anchors[part.Speaker]; ok {
				speaker = anchored
			}
			out = append(out, Segment{
				ID: core.NewID(time.Now()), Source: src, Speaker: speaker,
				Start: start, End: end, Text: text, Final: true,
			})
			prevText = text
			needTrim = false
			if speaker != "" {
				tail = append(tail, labeledLine{words: echoWords(text), speaker: speaker})
				if len(tail) > 8 {
					tail = tail[len(tail)-8:]
				}
				carry += "[" + mtdLabel(speaker) + "] " + text + "\n"
			}
		}
		if marked == 0 && strings.TrimSpace(res.Text) != "" {
			text := sanitizeSegmentText(res.Text, req, false)
			if text != "" {
				out = append(out, Segment{ID: core.NewID(time.Now()), Source: src, Start: offset, End: offset + asr.Duration(sub.Audio, rate), Text: text, Final: true})
			}
		}
		if runes := []rune(carry); len(runes) > 300 { // the last lines, at most a screen
			carry = string(runes[len(runes)-300:])
		}
		covered = time.Duration(ch.End) * time.Second / time.Duration(rate)
		needTrim = true
	}
	if onProgress != nil {
		onProgress(1)
	}
	return out, nil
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
	return diarizeTrack(ctx, SourceMic, d, req, rate, pcm, speech, nil)
}

func mtdSpeaker(speaker string) string {
	trimmed := strings.TrimSpace(speaker)
	if trimmed == "" {
		return ""
	}
	lower := strings.ToLower(trimmed)
	if strings.HasPrefix(trimmed, "SPEAKER_") {
		if n, err := strconv.Atoi(trimmed[len("SPEAKER_"):]); err == nil && n >= 0 {
			return fmt.Sprintf("s%d", n+1)
		}
	}
	for _, prefix := range []string{"speaker_", "speaker-", "speaker "} {
		if strings.HasPrefix(lower, prefix) {
			if n, err := strconv.Atoi(lower[len(prefix):]); err == nil && n >= 0 {
				if n == 0 {
					n = 1
				}
				return fmt.Sprintf("s%d", n)
			}
		}
	}
	if strings.HasPrefix(lower, "s") && len(lower) > 1 {
		if n, err := strconv.Atoi(lower[1:]); err == nil && n > 0 {
			return fmt.Sprintf("s%d", n)
		}
		return ""
	}
	if n, err := strconv.Atoi(lower); err == nil && n >= 0 {
		if n == 0 {
			n = 1
		}
		return fmt.Sprintf("s%d", n)
	}
	if len(trimmed) == 1 {
		u := strings.ToUpper(trimmed)[0]
		if u >= 'A' && u <= 'Z' {
			return fmt.Sprintf("s%d", int(u-'A'+1))
		}
	}
	return ""
}

// mtdLabel is a global speaker in the prompt's own format (s2 -> S02), so
// the next chunk continues the numbers it sees.
func mtdLabel(speaker string) string {
	n, ok := strings.CutPrefix(speaker, "s")
	if !ok {
		return speaker
	}
	v, err := strconv.Atoi(n)
	if err != nil || v <= 0 {
		return speaker
	}
	return fmt.Sprintf("S%02d", v)
}

// labeledLine is an emitted line's words and its global speaker.
type labeledLine struct {
	words   []string
	speaker string
}

// anchorSpeakers maps a chunk's labels to the earlier chunks' speakers.
// The model numbers the voices it hears from scratch, so a line it
// repeated from the previous chunk's audio (ending at or before covered)
// names the same voice under whatever number this chunk gave it.
func anchorSpeakers(parts []asr.SpeakerSegment, offset, covered time.Duration, tail []labeledLine) map[string]string {
	if covered <= 0 || len(tail) == 0 {
		return nil
	}
	anchors := map[string]string{}
	for _, part := range parts {
		if _, ok := anchors[part.Speaker]; ok {
			continue
		}
		if offset+part.End > covered {
			continue
		}
		words := echoWords(part.Text)
		if len(words) < 2 {
			continue // a one-word line anchors nothing: too many voices say it
		}
		for k := len(tail) - 1; k >= 0; k-- {
			if tail[k].speaker != "" && len(tail[k].words) >= 2 && sameWords(tail[k].words, words) {
				anchors[part.Speaker] = tail[k].speaker
				break
			}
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

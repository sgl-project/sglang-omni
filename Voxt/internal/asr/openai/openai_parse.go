package openai

import (
	"bufio"
	"encoding/json"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

func parseChatCompletions(raw []byte) (asr.Result, error) {
	var v struct {
		Choices []struct {
			Message struct {
				Content json.RawMessage `json:"content"`
			} `json:"message"`
		} `json:"choices"`
		Error json.RawMessage `json:"error"`
	}
	if err := json.Unmarshal(raw, &v); err != nil || len(v.Choices) == 0 && (len(v.Error) == 0 || string(v.Error) == "null") {
		return parse(raw)
	}
	if len(v.Error) > 0 && string(v.Error) != "null" {
		code, msg := asr.ErrorBody(raw)
		return asr.Result{}, asr.HTTPError(ID, http.StatusOK, code, msg)
	}
	content := v.Choices[0].Message.Content
	var text string
	if json.Unmarshal(content, &text) == nil {
		return asr.Result{Text: strings.TrimSpace(text)}, nil
	}
	var parts []struct {
		Text string `json:"text"`
	}
	if json.Unmarshal(content, &parts) == nil {
		var b strings.Builder
		for _, p := range parts {
			b.WriteString(p.Text)
		}
		return asr.Result{Text: strings.TrimSpace(b.String())}, nil
	}
	return asr.Result{}, nil
}

// parseSSEStream parses OpenAI-compatible and MOSS `/v1/audio/transcriptions`
// Server-Sent Events (`task.created`, `transcript.text.delta`,
// `transcript.segment.done`, `transcript.text.segment`, `transcript.text.done`,
// `[DONE]`, and `error`).
func parseSSEStream(r io.Reader, keepDiarize bool) (asr.Result, error) {
	type sseSegment struct {
		Start   float64 `json:"start"`
		End     float64 `json:"end"`
		Speaker string  `json:"speaker"`
		Text    string  `json:"text"`
	}
	type sseEvent struct {
		Type     string          `json:"type"`
		Delta    string          `json:"delta"`
		Text     *string         `json:"text"`
		Language string          `json:"language"`
		Duration float64         `json:"duration"`
		Speaker  string          `json:"speaker"`
		Start    float64         `json:"start"`
		End      float64         `json:"end"`
		Segments []sseSegment    `json:"segments"`
		MetaInfo *struct {
			AudioDurationS float64 `json:"audio_duration_s"`
		} `json:"meta_info"`
		Error json.RawMessage `json:"error"`
	}

	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 64*1024), 4<<20)

	var deltaBuf strings.Builder
	var segs []sseSegment
	var doneText *string
	var doneSegments []sseSegment
	var lang string
	var duration float64

	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, ":") || strings.HasPrefix(line, "event:") || strings.HasPrefix(line, "id:") || strings.HasPrefix(line, "retry:") {
			continue
		}
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if payload == "" {
			continue
		}
		if payload == "[DONE]" {
			break
		}
		var ev sseEvent
		if err := json.Unmarshal([]byte(payload), &ev); err != nil {
			continue
		}
		if ev.Type == "error" || (len(ev.Error) > 0 && string(ev.Error) != "null") {
			code, msg := asr.ErrorBody([]byte(payload))
			if msg == "" {
				msg = asr.Clip(payload, 200)
			}
			return asr.Result{}, asr.HTTPError(ID, http.StatusBadGateway, code, msg)
		}
		switch ev.Type {
		case "transcript.text.delta":
			if ev.Delta != "" {
				deltaBuf.WriteString(ev.Delta)
			}
		case "transcript.segment.done", "transcript.text.segment":
			if ev.Text != nil {
				segs = append(segs, sseSegment{
					Start:   ev.Start,
					End:     ev.End,
					Speaker: ev.Speaker,
					Text:    *ev.Text,
				})
			}
		case "transcript.text.done":
			doneText = ev.Text
			if len(ev.Segments) > 0 {
				doneSegments = ev.Segments
			}
			if ev.Language != "" {
				lang = ev.Language
			}
			if ev.Duration > 0 {
				duration = ev.Duration
			} else if ev.MetaInfo != nil && ev.MetaInfo.AudioDurationS > 0 {
				duration = ev.MetaInfo.AudioDurationS
			}
		}
	}
	if err := scanner.Err(); err != nil {
		return asr.Result{}, &asr.Error{Kind: asr.KindNetwork, Provider: ID, Detail: "reading SSE stream", Err: err, Retryable: true}
	}

	rawSegments := doneSegments
	if len(rawSegments) == 0 {
		rawSegments = segs
	}

	var text string
	switch {
	case doneText != nil && strings.TrimSpace(*doneText) != "":
		text = *doneText
	case deltaBuf.Len() > 0:
		text = deltaBuf.String()
	case len(rawSegments) > 0:
		parts := make([]string, 0, len(rawSegments))
		for _, sg := range rawSegments {
			if t := strings.TrimSpace(sg.Text); t != "" {
				parts = append(parts, t)
			}
		}
		text = strings.Join(parts, " ")
	}

	var outSegs []asr.SpeakerSegment
	if keepDiarize {
		if len(rawSegments) > 0 {
			outSegs = make([]asr.SpeakerSegment, 0, len(rawSegments))
			for _, sg := range rawSegments {
				cleanText := strings.TrimSpace(stripMOSSDiarizeTags(sg.Text))
				if cleanText == "" {
					continue
				}
				startDur := time.Duration(max(sg.Start, 0) * float64(time.Second))
				endDur := time.Duration(max(sg.End, sg.Start) * float64(time.Second))
				outSegs = append(outSegs, asr.SpeakerSegment{
					Start:   startDur,
					End:     endDur,
					Speaker: strings.TrimSpace(sg.Speaker),
					Text:    cleanText,
				})
			}
		} else if parsed := parseInlineMOSSSegments(text); len(parsed) > 0 {
			outSegs = parsed
		}
	}

	return asr.Result{
		Text:     strings.TrimSpace(text),
		Lang:     lang,
		Duration: time.Duration(duration * float64(time.Second)),
		Segments: outSegs,
	}, nil
}

// parse reads {"text": …} (with "language" and "duration" in the
// verbose format), or a plain text answer.
func parse(raw []byte) (asr.Result, error) {
	return parseWithMode(raw, false)
}

func parseWithMode(raw []byte, keepDiarize bool) (asr.Result, error) {
	s := strings.TrimSpace(string(raw))
	if !strings.HasPrefix(s, "{") {
		res := asr.Result{Text: s}
		if keepDiarize {
			res.Segments = parseInlineMOSSSegments(s)
		}
		return res, nil
	}
	var v struct {
		Text     *string `json:"text"`
		Language string  `json:"language"`
		Duration float64 `json:"duration"`
		Segments []struct {
			Start   float64 `json:"start"`
			End     float64 `json:"end"`
			Speaker string  `json:"speaker"`
			Text    string  `json:"text"`
		} `json:"segments"`
		Error json.RawMessage `json:"error"`
	}
	if err := json.Unmarshal(raw, &v); err != nil {
		return asr.Result{}, &asr.Error{Kind: asr.KindProtocol, Provider: ID, Detail: asr.Clip(s, 200), Err: err}
	}
	if len(v.Error) > 0 && string(v.Error) != "null" {
		code, msg := asr.ErrorBody(raw)
		return asr.Result{}, asr.HTTPError(ID, 500, code, msg)
	}
	var text string
	switch {
	case v.Text != nil && (strings.TrimSpace(*v.Text) != "" || len(v.Segments) == 0):
		text = *v.Text
	case len(v.Segments) > 0:
		parts := make([]string, 0, len(v.Segments))
		for _, sg := range v.Segments {
			parts = append(parts, strings.TrimSpace(sg.Text))
		}
		text = strings.Join(parts, " ")
	default:
		return asr.Result{}, &asr.Error{Kind: asr.KindProtocol, Provider: ID, Detail: "the answer has no text: " + asr.Clip(s, 200)}
	}
	var segs []asr.SpeakerSegment
	if keepDiarize {
		if len(v.Segments) > 0 {
			segs = make([]asr.SpeakerSegment, 0, len(v.Segments))
			for _, sg := range v.Segments {
				cleanText := strings.TrimSpace(stripMOSSDiarizeTags(sg.Text))
				if cleanText == "" {
					continue
				}
				startDur := time.Duration(max(sg.Start, 0) * float64(time.Second))
				endDur := time.Duration(max(sg.End, sg.Start) * float64(time.Second))
				segs = append(segs, asr.SpeakerSegment{
					Start:   startDur,
					End:     endDur,
					Speaker: strings.TrimSpace(sg.Speaker),
					Text:    cleanText,
				})
			}
		} else if parsed := parseInlineMOSSSegments(text); len(parsed) > 0 {
			segs = parsed
		}
	}
	return asr.Result{
		Text:     strings.TrimSpace(text),
		Lang:     v.Language,
		Duration: time.Duration(v.Duration * float64(time.Second)),
		Segments: segs,
	}, nil
}

// parseInlineMOSSSegments parses MOSS inline transcript tags such as
// `[0.12][S01] Hello [3.45][3.60][S02] World [5.00]` as a fallback when a
// server returns plain tagged text instead of structured `segments`.
func parseInlineMOSSSegments(raw string) []asr.SpeakerSegment {
	if !strings.Contains(raw, "[S") && !strings.Contains(raw, "[s") {
		return nil
	}
	var out []asr.SpeakerSegment
	cur := asr.SpeakerSegment{}
	var buf strings.Builder
	flush := func(endSec float64) {
		txt := strings.TrimSpace(buf.String())
		buf.Reset()
		if txt == "" || cur.Speaker == "" {
			return
		}
		if endSec > 0 {
			cur.End = time.Duration(endSec * float64(time.Second))
		}
		if cur.End < cur.Start {
			cur.End = cur.Start
		}
		cur.Text = txt
		out = append(out, cur)
	}
	i := 0
	for i < len(raw) {
		if raw[i] == '[' {
			if closeIdx := strings.IndexByte(raw[i+1:], ']'); closeIdx >= 0 {
				tag := strings.TrimSpace(raw[i+1 : i+1+closeIdx])
				if sec, ok := parseBracketSeconds(tag); ok {
					if buf.Len() > 0 && cur.Speaker != "" {
						flush(sec)
						cur = asr.SpeakerSegment{}
					} else {
						cur.Start = time.Duration(sec * float64(time.Second))
					}
					i += closeIdx + 2
					continue
				}
				if len(tag) >= 2 && (tag[0] == 'S' || tag[0] == 's') && isDigits(tag[1:]) {
					if buf.Len() > 0 && cur.Speaker != "" {
						flush(0)
						cur = asr.SpeakerSegment{Start: cur.End}
					}
					cur.Speaker = tag
					i += closeIdx + 2
					continue
				}
			}
		}
		buf.WriteByte(raw[i])
		i++
	}
	if buf.Len() > 0 && cur.Speaker != "" {
		flush(0)
	}
	return out
}

func parseBracketSeconds(s string) (float64, bool) {
	if s == "" {
		return 0, false
	}
	// Accept "12.34" or "00:12.34"
	if strings.Contains(s, ":") {
		parts := strings.Split(s, ":")
		if len(parts) == 2 {
			m, err1 := strconv.ParseFloat(parts[0], 64)
			sec, err2 := strconv.ParseFloat(parts[1], 64)
			if err1 == nil && err2 == nil && m >= 0 && sec >= 0 {
				return m*60 + sec, true
			}
		}
		return 0, false
	}
	v, err := strconv.ParseFloat(s, 64)
	if err != nil || v < 0 {
		return 0, false
	}
	return v, true
}

func isDigits(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return true
}

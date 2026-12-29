package voxtcore

import (
	"cmp"
	"context"
	"fmt"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/openai"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

const (
	MethodDiarize          = "speech.diarize"
	MethodMeetingSummarize = "meeting.summarize"
	MethodMeetingFollowUp  = "meeting.followup"
)

// SessionNote is a user bookmark or typed note captured during recording.
type SessionNote struct {
	TimestampMS int64  `json:"timestampMS"`
	Kind        string `json:"kind,omitempty"`
	Text        string `json:"text,omitempty"`
}

// MeetingSummarySource is one chronological recording input for multi-session
// combined summaries (N:M artifact lineage).
type MeetingSummarySource struct {
	ID           string            `json:"id,omitempty"`
	Title        string            `json:"title,omitempty"`
	DateLabel    string            `json:"dateLabel,omitempty"`
	DurationMS   int64             `json:"durationMS,omitempty"`
	Segments     []SpeakerSegment  `json:"segments,omitempty"`
	Transcript   string            `json:"transcript,omitempty"`
	SpeakerNames map[string]string `json:"speakerNames,omitempty"`
	Notes        []SessionNote     `json:"notes,omitempty"`
}

// MeetingSummaryRequest asks the shared Go meeting summarizer to produce a
// structured title, summary body, key takeaways, and action items from
// speaker-attributed turns, a single-speaker transcript, or multiple sources.
type MeetingSummaryRequest struct {
	Segments     []SpeakerSegment       `json:"segments,omitempty"`
	Transcript   string                 `json:"transcript,omitempty"`
	SpeakerNames map[string]string      `json:"speakerNames,omitempty"`
	DurationMS   int64                  `json:"durationMS,omitempty"`
	MainLanguage string                 `json:"mainLanguage,omitempty"`
	Prompt       string                 `json:"prompt,omitempty"`
	TemplateID   string                 `json:"templateID,omitempty"`
	Instruction  string                 `json:"instruction,omitempty"`
	Notes        []SessionNote          `json:"notes,omitempty"`
	Sources      []MeetingSummarySource `json:"sources,omitempty"`
	Provider     Provider               `json:"provider"`
}

// MeetingSummaryResult is the structured summary returned by `meeting.summarize`
// and completed `meeting.summarize.poll` calls.
type MeetingSummaryResult struct {
	Title         string   `json:"title"`
	Body          string   `json:"body"`
	Takeaways     []string `json:"takeaways,omitempty"`
	Todos         []string `json:"todos,omitempty"`
	LatencyMillis int64    `json:"latencyMillis"`
	RotatedKey    string   `json:"rotatedKey,omitempty"`
}

func (r MeetingSummaryResult) rotatedKeyValue() string { return r.RotatedKey }

// MeetingFollowUpMessage is one prior turn in a meeting follow-up conversation.
type MeetingFollowUpMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// MeetingFollowUpRequest asks a follow-up question grounded in the meeting
// transcript and existing summary via `meeting.AnswerFollowUp`.
type MeetingFollowUpRequest struct {
	Segments     []SpeakerSegment         `json:"segments,omitempty"`
	Transcript   string                   `json:"transcript,omitempty"`
	SpeakerNames map[string]string        `json:"speakerNames,omitempty"`
	SummaryTitle string                   `json:"summaryTitle,omitempty"`
	SummaryBody  string                   `json:"summaryBody,omitempty"`
	Takeaways    []string                 `json:"takeaways,omitempty"`
	Todos        []string                 `json:"todos,omitempty"`
	History      []MeetingFollowUpMessage `json:"history,omitempty"`
	Question     string                   `json:"question"`
	MainLanguage string                   `json:"mainLanguage,omitempty"`
	Provider     Provider                 `json:"provider"`
}

// MeetingFollowUpResult is returned by `meeting.followup`.
type MeetingFollowUpResult struct {
	Answer        string `json:"answer"`
	Model         string `json:"model,omitempty"`
	LatencyMillis int64  `json:"latencyMillis"`
	RotatedKey    string `json:"rotatedKey,omitempty"`
}

func (r MeetingFollowUpResult) rotatedKeyValue() string { return r.RotatedKey }

// Diarize runs desktop-parity 2-minute chunked diarization with cross-chunk
// speaker anchoring (`meeting.DiarizeAudio`) against any configured asr.Diarizer
// (e.g. hosted api.mosi.cn MOSS-TD or self-hosted sglang-omni MTD).
func Diarize(ctx context.Context, req SpeechRequest, client *http.Client) (SpeechResult, error) {
	audio, err := os.ReadFile(req.Path)
	if err != nil {
		return SpeechResult{}, err
	}
	pcm, rate, channels, err := asr.ReadWAV(audio)
	if err != nil {
		return SpeechResult{}, err
	}
	if channels != 1 || rate != asr.SampleRate {
		return SpeechResult{}, fmt.Errorf("voxtcore: expected %d Hz mono PCM WAV, got %d Hz %d channels", asr.SampleRate, rate, channels)
	}
	preset := strings.TrimSpace(req.Preset)
	if preset == "" {
		preset = openai.ID
	}
	p, err := providers.NewASR(settings.Provider{
		ID: preset, Endpoint: req.Endpoint, Model: req.Model, AppID: req.AppID,
	}, req.Key, client)
	if err != nil {
		return SpeechResult{}, err
	}
	diarizer, ok := p.(asr.Diarizer)
	if !ok {
		return SpeechResult{}, fmt.Errorf("voxtcore: preset %q does not support speaker diarization", preset)
	}
	hints := make([]string, 0, len(req.Terms))
	for _, t := range req.Terms {
		hints = append(hints, t.Term)
	}
	var heard []string // DiarizeAudio asks for one part at a time
	start := time.Now()
	segs, err := meeting.DiarizeAudio(ctx, heardDiarizer{diarizer, &heard}, asr.FileRequest{
		SampleRate:    rate,
		Lang:          req.Language,
		LanguageHints: req.LanguageHints,
		Hints:         hints,
		Prompt:        req.Prompt,
	}, rate, pcm)
	if err != nil {
		return SpeechResult{}, err
	}
	wire := make([]SpeakerSegment, 0, len(segs))
	for i, sg := range segs {
		txt := strings.TrimSpace(sg.Text)
		if txt == "" {
			continue
		}
		id := sg.ID
		if id == "" {
			id = fmt.Sprintf("seg-%d", i+1)
		}
		wire = append(wire, SpeakerSegment{
			ID:      id,
			Speaker: sg.Speaker,
			StartMS: max(sg.Start.Milliseconds(), int64(0)),
			EndMS:   max(sg.End.Milliseconds(), sg.Start.Milliseconds()),
			Text:    txt,
			Final:   true,
		})
	}
	said := oneLanguage(heard)
	parts := make([]string, 0, len(wire))
	for _, sg := range writeSegments(chineseWriter(req.Script, req.Terms), wire, said) {
		parts = append(parts, sg.Text)
	}
	return SpeechResult{
		Language:      said,
		Text:          strings.Join(parts, "\n"),
		Model:         req.Model,
		LatencyMillis: time.Since(start).Milliseconds(),
		Segments:      wire,
	}, nil
}

func toMeetingSegments(in []SpeakerSegment, fallbackDuration time.Duration) ([]meeting.Segment, time.Duration) {
	duration := fallbackDuration
	if len(in) == 0 {
		return nil, duration
	}
	msegs := make([]meeting.Segment, 0, len(in))
	for _, sg := range in {
		txt := strings.TrimSpace(sg.Text)
		if txt == "" {
			continue
		}
		startDur := time.Duration(max(sg.StartMS, int64(0))) * time.Millisecond
		endDur := time.Duration(max(sg.EndMS, sg.StartMS)) * time.Millisecond
		if endDur > duration {
			duration = endDur
		}
		// No Source: the phone's one microphone hears everyone, and meeting.Others
		// takes a line marked as the microphone's for the user's own.
		msegs = append(msegs, meeting.Segment{
			ID:      sg.ID,
			Speaker: sg.Speaker,
			Start:   startDur,
			End:     endDur,
			Text:    txt,
			Final:   true,
		})
	}
	return msegs, duration
}

func toMeetingNotes(in []SessionNote) []meeting.SessionNote {
	if len(in) == 0 {
		return nil
	}
	out := make([]meeting.SessionNote, 0, len(in))
	for _, n := range in {
		out = append(out, meeting.SessionNote{
			TimestampMS: n.TimestampMS,
			Kind:        n.Kind,
			Text:        n.Text,
		})
	}
	return out
}

func prepareMeetingSummary(req MeetingSummaryRequest, client *http.Client) (chatter, func() string, meeting.SummarizeOptions, error) {
	chat, rotated, err := openLLMWithRotation(req.Provider, client)
	if err != nil {
		return nil, nil, meeting.SummarizeOptions{}, err
	}
	var record string
	var duration time.Duration
	var msegs []meeting.Segment
	notes := toMeetingNotes(req.Notes)

	if len(req.Sources) > 0 {
		sources := make([]meeting.SummarySource, 0, len(req.Sources))
		for _, src := range req.Sources {
			segs, segDur := toMeetingSegments(src.Segments, time.Duration(max(src.DurationMS, int64(0)))*time.Millisecond)
			sources = append(sources, meeting.SummarySource{
				ID:           src.ID,
				Title:        src.Title,
				DateLabel:    src.DateLabel,
				DurationMS:   segDur.Milliseconds(),
				Transcript:   src.Transcript,
				Segments:     segs,
				SpeakerNames: src.SpeakerNames,
				Notes:        toMeetingNotes(src.Notes),
			})
		}
		var sourceNotes []meeting.SessionNote
		record, duration, sourceNotes = meeting.FormatMultiSessionTranscript(sources)
		notes = append(notes, sourceNotes...)
		if req.DurationMS > 0 && duration == 0 {
			duration = time.Duration(req.DurationMS) * time.Millisecond
		}
	} else {
		record = strings.TrimSpace(req.Transcript)
		if req.DurationMS > 0 {
			duration = time.Duration(req.DurationMS) * time.Millisecond
		}
		msegs, duration = toMeetingSegments(req.Segments, duration)
		if len(msegs) > 0 {
			record = meeting.TranscriptRecordWithNotes(msegs, req.SpeakerNames, notes)
		}
	}
	if record == "" {
		return nil, nil, meeting.SummarizeOptions{}, ErrNoText
	}
	opts := meeting.SummarizeOptions{
		Template:     req.Prompt,
		TemplateID:   req.TemplateID,
		Instruction:  req.Instruction,
		Notes:        notes,
		Segments:     msegs,
		SpeakerNames: req.SpeakerNames,
		MainLanguage: req.MainLanguage,
		Transcript:   record,
		Duration:     duration,
		LocalLLM:     strings.EqualFold(strings.TrimSpace(req.Provider.Preset), "ollama"),
	}
	return chat, rotated, opts, nil
}

// SummarizeMeeting formats the transcript and generates a structured meeting
// summary via desktop-shared `meeting.Summarize` (whole-meeting-first with
// duration-scaled length and automatic 3000-word window fallback).
func SummarizeMeeting(ctx context.Context, req MeetingSummaryRequest, client *http.Client) (MeetingSummaryResult, error) {
	chat, rotated, opts, err := prepareMeetingSummary(req, client)
	if err != nil {
		return MeetingSummaryResult{}, err
	}
	start := time.Now()
	sum, err := meeting.Summarize(ctx, chat, opts)
	var rk string
	if rotated != nil {
		rk = rotated()
	}
	if err != nil {
		if isProviderSignedOut(err) {
			err = providerSignedOutError(err)
		}
		return MeetingSummaryResult{RotatedKey: rk}, attachRotatedKey(err, rk)
	}
	res := MeetingSummaryResult{
		Title:         strings.TrimSpace(sum.Title),
		Body:          strings.TrimSpace(sum.Body),
		Takeaways:     sum.Takeaways,
		Todos:         sum.Todos,
		LatencyMillis: time.Since(start).Milliseconds(),
		RotatedKey:    rk,
	}
	return res, nil
}

type modelCapturingChat struct {
	inner chatter
	model string
}

func (m *modelCapturingChat) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	resp, err := m.inner.Chat(ctx, req)
	if err == nil && strings.TrimSpace(resp.Model) != "" {
		m.model = strings.TrimSpace(resp.Model)
	}
	return resp, err
}

// FollowUpMeeting answers a multi-turn follow-up question grounded in the
// meeting transcript and existing summary via `meeting.AnswerFollowUp`
// (CJK-bigram window scoring with 6000-word budget).
func FollowUpMeeting(ctx context.Context, req MeetingFollowUpRequest, client *http.Client) (MeetingFollowUpResult, error) {
	question := strings.TrimSpace(req.Question)
	if question == "" {
		return MeetingFollowUpResult{}, &Error{Code: CodeParams, Message: "question is required"}
	}
	chat, rotated, err := openLLMWithRotation(req.Provider, client)
	if err != nil {
		return MeetingFollowUpResult{}, err
	}
	record := strings.TrimSpace(req.Transcript)
	if msegs, _ := toMeetingSegments(req.Segments, 0); len(msegs) > 0 {
		record = meeting.TranscriptRecord(msegs, req.SpeakerNames)
	}
	if record == "" {
		return MeetingFollowUpResult{}, ErrNoText
	}
	var sum *meeting.Summary
	if strings.TrimSpace(req.SummaryTitle) != "" || strings.TrimSpace(req.SummaryBody) != "" || len(req.Takeaways) > 0 || len(req.Todos) > 0 {
		sum = &meeting.Summary{
			Title:     req.SummaryTitle,
			Body:      req.SummaryBody,
			Takeaways: req.Takeaways,
			Todos:     req.Todos,
		}
	}
	history := make([]meeting.ChatMessage, 0, len(req.History))
	for _, h := range req.History {
		if strings.TrimSpace(h.Content) == "" {
			continue
		}
		history = append(history, meeting.ChatMessage{Role: h.Role, Content: h.Content})
	}
	capturing := &modelCapturingChat{inner: chat}
	start := time.Now()
	answer, err := meeting.AnswerFollowUp(ctx, capturing, req.MainLanguage, record, sum, history, question, nil)
	var rk string
	if rotated != nil {
		rk = rotated()
	}
	if err != nil {
		if isProviderSignedOut(err) {
			err = providerSignedOutError(err)
		}
		return MeetingFollowUpResult{RotatedKey: rk}, attachRotatedKey(err, rk)
	}
	res := MeetingFollowUpResult{
		Answer:        strings.TrimSpace(answer),
		Model:         cmp.Or(capturing.model, strings.TrimSpace(req.Provider.Model)),
		LatencyMillis: time.Since(start).Milliseconds(),
		RotatedKey:    rk,
	}
	return res, nil
}

package voxtcore

import (
	"cmp"
	"context"
	"encoding/base64"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/openai"
	"github.com/sgl-project/sglang-omni/Voxt/internal/dsp"
	"github.com/sgl-project/sglang-omni/Voxt/internal/lang"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

const (
	MethodWarmup       = "warmup"
	MethodStreamStart  = "speech.stream.start"
	MethodStreamPush   = "speech.stream.push"
	MethodStreamFinish = "speech.stream.finish"
	MethodStreamCancel = "speech.stream.cancel"
)

// WarmupRequest opens TCP/TLS connections to the configured LLM backend while
// the user is still speaking, eliminating cold handshake latency at Stop.
type WarmupRequest struct {
	Provider *Provider `json:"provider,omitempty"`
}

type WarmupResult struct {
	Warmed        bool  `json:"warmed"`
	LatencyMillis int64 `json:"latencyMillis"`
}

// StreamStartRequest opens a live streaming ASR session when the chosen speech
// provider implements asr.Streamer (e.g. Doubao, Aliyun Qwen3-ASR).
type StreamStartRequest struct {
	Preset                   string   `json:"preset,omitempty"`
	Endpoint                 string   `json:"endpoint,omitempty"`
	Model                    string   `json:"model,omitempty"`
	Key                      string   `json:"key,omitempty"`
	AppID                    string   `json:"appID,omitempty"`
	Language                 string   `json:"language,omitempty"`
	LanguageHints            []string `json:"languageHints,omitempty"`
	Prompt                   string   `json:"prompt,omitempty"`
	Script                   string   `json:"script,omitempty"` // as SpeechRequest's
	Terms                    []Term   `json:"terms,omitempty"`
	EnableSpeakerDiarization bool     `json:"enableSpeakerDiarization,omitempty"`
}

type StreamStartResult struct {
	Streaming bool   `json:"streaming"`
	StreamID  string `json:"streamID,omitempty"`
}

type StreamPushRequest struct {
	StreamID  string `json:"streamID"`
	PCMBase64 string `json:"pcmBase64"`
}

type StreamPushResult struct {
	BytesSent int              `json:"bytesSent"`
	Partial   string           `json:"partial,omitempty"`
	Segments  []SpeakerSegment `json:"segments,omitempty"`
	// Language is the one the service reported so far.
	Language string `json:"language,omitempty"`
}

type StreamFinishRequest struct {
	StreamID string `json:"streamID"`
}

type StreamCancelRequest struct {
	StreamID string `json:"streamID"`
}

type StreamCancelResult struct {
	Closed bool `json:"closed"`
}

// sharedHTTPClient reuses persistent HTTP/2 & TLS keep-alive connections across
// warmup, ASR, and LLM calls on mobile networks.
var sharedHTTPClient = &http.Client{
	Transport: &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		MaxIdleConns:          16,
		MaxIdleConnsPerHost:   8,
		IdleConnTimeout:       90 * time.Second,
		TLSHandshakeTimeout:   10 * time.Second,
		ExpectContinueTimeout: 1 * time.Second,
		ForceAttemptHTTP2:     true,
	},
}

type activeStream struct {
	provider string
	stream   asr.Stream
	fe       *dsp.AdaptiveFrontEnd
	feMu     sync.Mutex
	writer   lang.ChineseWriter
	cancel   context.CancelFunc
	done     chan struct{}
	mu       sync.Mutex
	partial  string
	piece    string
	said     string // the language the service reported so far
	segments []asr.SpeakerSegment
	finalRes asr.Result
	hasFinal bool
	finalErr error
}

func (a *activeStream) readLoop() {
	defer close(a.done)
	defer func() {
		if rec := recover(); rec != nil {
			a.mu.Lock()
			a.finalErr = fmt.Errorf("internal stream error: %v", rec)
			a.mu.Unlock()
		}
	}()
	for ev := range a.stream.Events() {
		func() {
			a.mu.Lock()
			defer a.mu.Unlock()
			a.said = cmp.Or(ev.Result.Lang, a.said)
			switch ev.Kind {
			case asr.EventPartial, asr.EventCandidate:
				if strings.TrimSpace(ev.Text) != "" {
					a.partial = ev.Text
				}
				if len(ev.Result.Segments) > 0 {
					a.segments = append([]asr.SpeakerSegment(nil), ev.Result.Segments...)
				}
			case asr.EventPiece:
				if strings.TrimSpace(ev.Text) != "" {
					a.piece = ev.Text
					a.partial = ev.Text
				}
				if len(ev.Result.Segments) > 0 {
					a.segments = append([]asr.SpeakerSegment(nil), ev.Result.Segments...)
				}
			case asr.EventFinal:
				a.finalRes = ev.Result
				if strings.TrimSpace(a.finalRes.Text) == "" {
					a.finalRes.Text = ev.Text
				}
				if len(a.finalRes.Segments) == 0 && len(a.segments) > 0 {
					a.finalRes.Segments = append([]asr.SpeakerSegment(nil), a.segments...)
				}
				a.hasFinal = true
			case asr.EventError:
				a.finalErr = ev.Err
			}
		}()
	}
}

func (a *activeStream) latestPartial() (string, []SpeakerSegment, string) {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.writer.Write(cmp.Or(a.partial, a.piece), a.said), writeSegments(a.writer, toWireSegments(a.segments, false), a.said), a.said
}

func toWireSegments(in []asr.SpeakerSegment, forceFinal bool) []SpeakerSegment {
	if len(in) == 0 {
		return nil
	}
	out := make([]SpeakerSegment, 0, len(in))
	for i, seg := range in {
		txt := strings.TrimSpace(seg.Text)
		if txt == "" {
			continue
		}
		out = append(out, SpeakerSegment{
			ID:      fmt.Sprintf("seg-%d", i+1),
			Speaker: seg.Speaker,
			StartMS: max(seg.Start.Milliseconds(), int64(0)),
			EndMS:   max(seg.End.Milliseconds(), seg.Start.Milliseconds()),
			Text:    txt,
			Final:   forceFinal || seg.Final,
		})
	}
	return out
}

func (a *activeStream) salvagedText() string {
	if s, ok := a.stream.(asr.Salvager); ok {
		if text := strings.TrimSpace(s.Salvage()); text != "" {
			return text
		}
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	return strings.TrimSpace(cmp.Or(a.piece, a.partial))
}

var nextStreamSeq atomic.Uint64

func (c *Calls) httpClient() *http.Client {
	if c.HTTP != nil {
		return c.HTTP
	}
	return sharedHTTPClient
}

func (c *Calls) openASRProvider(req StreamStartRequest) (asr.Provider, error) {
	if c.newASR != nil {
		return c.newASR(req, c.httpClient())
	}
	preset := strings.TrimSpace(req.Preset)
	if preset == "" {
		preset = openai.ID
	}
	return providers.NewASR(settings.Provider{
		ID: preset, Endpoint: req.Endpoint, Model: req.Model, AppID: req.AppID,
	}, req.Key, c.httpClient())
}

// Warmup opens a warm TCP/TLS connection to the configured LLM service while
// recording is in progress. Never fails a session; returns Warmed=false if unconfigured.
func Warmup(ctx context.Context, req WarmupRequest, client *http.Client) WarmupResult {
	start := time.Now()
	if req.Provider == nil {
		return WarmupResult{Warmed: false, LatencyMillis: 0}
	}
	backend, err := openBackend(*req.Provider, client)
	if err != nil {
		return WarmupResult{Warmed: false, LatencyMillis: time.Since(start).Milliseconds()}
	}
	warmCtx, cancel := context.WithTimeout(ctx, 4*time.Second)
	defer cancel()
	if conn, ok := any(backend).(llm.Connector); ok {
		if err := conn.Connect(warmCtx); err == nil {
			return WarmupResult{Warmed: true, LatencyMillis: time.Since(start).Milliseconds()}
		}
	}
	return WarmupResult{Warmed: false, LatencyMillis: time.Since(start).Milliseconds()}
}

func (c *Calls) streamStart(ctx context.Context, req StreamStartRequest) (StreamStartResult, error) {
	p, err := c.openASRProvider(req)
	if err != nil {
		return StreamStartResult{}, speechError{err}
	}
	streamer, ok := p.(asr.Streamer)
	if !ok || !p.Caps().Stream {
		return StreamStartResult{Streaming: false}, nil
	}
	hints := make([]string, 0, len(req.Terms))
	for _, t := range req.Terms {
		hints = append(hints, t.Term)
	}
	streamCtx, streamCancel := context.WithCancel(context.Background())
	// Honor caller cancellation during the Open handshake.
	stopWatch := context.AfterFunc(ctx, streamCancel)
	s, err := streamer.Open(streamCtx, asr.StreamRequest{
		SampleRate:               asr.SampleRate,
		Lang:                     req.Language,
		LanguageHints:            req.LanguageHints,
		Hints:                    hints,
		Prompt:                   req.Prompt,
		EarlyPieces:              true,
		EnableSpeakerDiarization: req.EnableSpeakerDiarization,
	})
	if !stopWatch() {
		if s != nil {
			s.Close()
		}
		streamCancel()
		return StreamStartResult{}, context.Canceled
	}
	if err != nil {
		streamCancel()
		return StreamStartResult{}, speechError{err}
	}
	id := "s" + strconv.FormatUint(nextStreamSeq.Add(1), 10)
	as := &activeStream{
		provider: cmp.Or(strings.TrimSpace(req.Preset), openai.ID),
		stream:   s,
		fe:       dsp.NewAdaptiveFrontEnd(asr.SampleRate, dsp.AdaptiveDefaults()),
		cancel:   streamCancel,
		done:     make(chan struct{}),
		writer:   chineseWriter(req.Script, req.Terms),
	}
	go as.readLoop()

	c.mu.Lock()
	if c.streams == nil {
		c.streams = map[string]*activeStream{}
	}
	c.streams[id] = as
	c.mu.Unlock()
	return StreamStartResult{Streaming: true, StreamID: id}, nil
}

func (c *Calls) streamPush(req StreamPushRequest) (StreamPushResult, error) {
	c.mu.Lock()
	as := c.streams[req.StreamID]
	c.mu.Unlock()
	if as == nil {
		return StreamPushResult{}, &Error{Code: CodeSpeech, Message: fmt.Sprintf("unknown stream %q", req.StreamID)}
	}
	pcm, err := base64.StdEncoding.DecodeString(req.PCMBase64)
	if err != nil {
		return StreamPushResult{}, &Error{Code: CodeParams, Message: err.Error()}
	}
	if len(pcm) > 0 {
		as.feMu.Lock()
		cleaned := as.fe.Process(pcm)
		as.feMu.Unlock()
		if len(cleaned) > 0 {
			if err := as.stream.Send(cleaned); err != nil {
				return StreamPushResult{}, speechError{err}
			}
		}
	}
	partial, segs, said := as.latestPartial()
	return StreamPushResult{BytesSent: len(pcm), Partial: partial, Segments: segs, Language: said}, nil
}

func (a *activeStream) close(ctx context.Context) {
	a.cancel()
	a.stream.Close()
	timer := time.NewTimer(3 * time.Second)
	defer timer.Stop()
	select {
	case <-a.done:
	case <-ctx.Done():
	case <-timer.C:
	}
	a.feMu.Lock()
	if a.fe != nil {
		a.fe.Close()
	}
	a.feMu.Unlock()
}

func (c *Calls) streamFinish(ctx context.Context, req StreamFinishRequest) (SpeechResult, error) {
	c.mu.Lock()
	as := c.streams[req.StreamID]
	delete(c.streams, req.StreamID)
	c.mu.Unlock()
	if as == nil {
		return SpeechResult{}, &Error{Code: CodeSpeech, Message: fmt.Sprintf("unknown stream %q", req.StreamID)}
	}
	defer as.close(context.Background())
	start := time.Now()
	as.feMu.Lock()
	var tail []byte
	var audioRep dsp.AdaptiveReport
	if as.fe != nil {
		tail = as.fe.Flush()
		audioRep = as.fe.Report()
	}
	as.feMu.Unlock()
	if len(tail) > 0 {
		_ = as.stream.Send(tail)
	}
	finishErr := as.stream.Finish()
	wait := asr.FinalTimeout
	if finishErr != nil {
		// Give the reader a chance to report a more specific provider error.
		wait = 500 * time.Millisecond
	}
	timer := time.NewTimer(wait)
	defer timer.Stop()
	select {
	case <-as.done:
	case <-timer.C:
		if finishErr == nil {
			finishErr = &asr.Error{Kind: asr.KindNetwork, Provider: as.provider, Detail: "no final result in time", Retryable: true}
		}
	case <-ctx.Done():
		return SpeechResult{}, ctx.Err()
	}

	as.mu.Lock()
	hasFinal := as.hasFinal
	finalRes := as.finalRes
	finalErr := as.finalErr
	said := as.said
	as.mu.Unlock()

	if hasFinal && strings.TrimSpace(finalRes.Text) != "" {
		return SpeechResult{
			Text:          as.writer.Write(strings.TrimSpace(finalRes.Text), finalRes.Lang),
			Language:      finalRes.Lang,
			Model:         finalRes.Model,
			LatencyMillis: time.Since(start).Milliseconds(),
			AudioReport:   &audioRep,
			Segments:      writeSegments(as.writer, toWireSegments(finalRes.Segments, true), finalRes.Lang),
		}, nil
	}
	if salvaged := as.salvagedText(); salvaged != "" {
		_, salvagedSegs, _ := as.latestPartial()
		return SpeechResult{
			Text:          as.writer.Write(salvaged, said),
			LatencyMillis: time.Since(start).Milliseconds(),
			AudioReport:   &audioRep,
			Segments:      salvagedSegs,
		}, nil
	}
	if finalErr != nil {
		return SpeechResult{}, speechError{finalErr}
	}
	if finishErr != nil {
		return SpeechResult{}, speechError{finishErr}
	}
	return SpeechResult{}, ErrNoText
}

func (c *Calls) streamCancel(ctx context.Context, req StreamCancelRequest) StreamCancelResult {
	c.mu.Lock()
	as := c.streams[req.StreamID]
	delete(c.streams, req.StreamID)
	c.mu.Unlock()
	if as == nil {
		return StreamCancelResult{Closed: false}
	}
	as.close(ctx)
	return StreamCancelResult{Closed: true}
}

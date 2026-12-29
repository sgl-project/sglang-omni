// Package muse implements Meta's Muse Voice Transcribe for dictation and recordings.
package muse

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"io"
	"mime/multipart"
	"net/http"
	"net/textproto"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/lang"
)

const (
	ID              = "muse"
	DefaultEndpoint = "wss://api.meta.ai/v1/asr/realtime"
	DefaultModel    = "muse-voice-transcribe-1.0"

	// https://dev.meta.ai/docs/speech-to-text
	maxRecording = 10 * time.Minute
	maxBodyBytes = 32_000_000

	// The documentation gives no limit for keywords (read 2026-12-25), so
	// this is what Doubao's live endpoint takes. Raise it when Meta
	// publishes one, or when a longer list is measured to help.
	maxKeywordTokens = 100
)

// Client uses one Model API key for both endpoints.
type Client struct {
	realtime, upload, model, key string
	stream                       *bool
	http, ws                     *http.Client
	// finalTimeout bounds the wait for a normal close after Finish
	// (asr.FinalTimeout); tests shorten it.
	finalTimeout time.Duration
}

// New accepts the realtime URL. Both routes must use the configured host,
// including when the user points Voxt at a relay.
func New(cfg asr.Config) (*Client, error) {
	key := strings.TrimSpace(cfg.Key)
	if key == "" {
		return nil, asr.Errorf(ID, asr.KindConfig, "no API key")
	}
	u, err := asr.CheckEndpoint(ID, cmp.Or(strings.TrimSpace(cfg.Endpoint), DefaultEndpoint), "wss")
	if err != nil {
		return nil, err
	}
	realtime := u.String()
	u.Scheme = strings.Replace(u.Scheme, "ws", "http", 1)
	if prefix, ok := strings.CutSuffix(strings.TrimSuffix(u.Path, "/"), "/realtime"); ok {
		u.Path = prefix + "/transcribe"
	}
	client := *cmp.Or(cfg.HTTPClient, http.DefaultClient)
	ws := asr.WSClient(&client)
	// A redirected socket would receive the credential in its first frame.
	client.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	ws.CheckRedirect = client.CheckRedirect
	return &Client{realtime: realtime, upload: u.String(), model: cmp.Or(strings.TrimSpace(cfg.Model), DefaultModel),
		key: key, stream: cfg.Stream, http: &client, ws: ws, finalTimeout: asr.FinalTimeout}, nil
}

func (c *Client) Caps() asr.Caps {
	return asr.Caps{Stream: c.stream == nil || *c.stream, File: true, Hints: true, MaxDuration: maxRecording}
}

type request struct {
	Model         string   `json:"model"`
	Mode          string   `json:"mode"`
	AudioEncoding string   `json:"audioEncoding"`
	Keywords      []string `json:"keywords,omitempty"`
	LanguageBias  []string `json:"languageBias,omitempty"`
}

func (c *Client) settings(encoding, language string, hints []string) request {
	r := request{Model: c.model, Mode: "PUSH_TO_TALK", AudioEncoding: encoding, Keywords: asr.FitHints(hints, 0, maxKeywordTokens)}
	// Muse accepts names from its language list. Omit unsupported hints for auto-detection.
	l, _ := lang.Lookup(language)
	switch l.Code {
	case "zh":
		r.LanguageBias = []string{"Mandarin Chinese"}
	case "fil":
		r.LanguageBias = []string{"Tagalog"}
	case "ar", "bn", "nl", "en", "fr", "de", "he", "hi", "id", "it", "ja", "kn", "ko", "ms", "mr", "pl", "pt", "es", "ta", "te", "th", "tr", "vi":
		r.LanguageBias = []string{l.Name}
	}
	return r
}

// Transcribe sends a recording over HTTP. Replaying buffered PCM at full
// speed would exceed the realtime API's backlog limit.
func (c *Client) Transcribe(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	switch req.Format {
	case "wav", "":
		pcm, rate, channels, err := asr.ReadWAV(req.Audio)
		if err != nil || channels != 1 {
			return asr.Result{}, asr.Errorf(ID, asr.KindAudio, "expected a mono PCM16 WAV")
		}
		req.Audio, req.SampleRate, req.Format = pcm, rate, "pcm"
	case "pcm":
		req.SampleRate = cmp.Or(req.SampleRate, asr.SampleRate)
	default:
		return asr.Result{}, asr.Errorf(ID, asr.KindAudio, "expected PCM16 or WAV")
	}
	if (req.SampleRate != asr.SampleRate && req.SampleRate != 24000) || len(req.Audio)%2 != 0 || len(req.Audio) == 0 {
		return asr.Result{}, asr.Errorf(ID, asr.KindAudio, "expected PCM16 at 16 or 24 kHz")
	}
	const wavHeader = 44
	limit := wavHeader + int(maxRecording/time.Second)*req.SampleRate*2
	res, err := asr.TranscribeInPieces(ctx, req, limit, c.transcribe)
	return res, asr.HideKey(err, c.key)
}

func (c *Client) transcribe(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	var body bytes.Buffer
	form := multipart.NewWriter(&body)
	settings, err := form.CreatePart(textproto.MIMEHeader{
		"Content-Disposition": {`form-data; name="request"`},
		"Content-Type":        {"application/json"},
	})
	if err == nil {
		err = json.NewEncoder(settings).Encode(c.settings("WAV", req.Lang, req.Hints))
	}
	if err == nil {
		var audio io.Writer
		audio, err = form.CreatePart(textproto.MIMEHeader{
			"Content-Disposition": {`form-data; name="audio"; filename="audio.wav"`},
			"Content-Type":        {"audio/wav"},
		})
		if err == nil {
			_, err = audio.Write(asr.WAV(req.Audio, req.SampleRate))
		}
	}
	if err == nil {
		err = form.Close()
	}
	if err != nil {
		return asr.Result{}, asr.Errorf(ID, asr.KindProtocol, "building multipart request: %v", err)
	}
	if body.Len() > maxBodyBytes {
		return asr.Result{}, asr.Errorf(ID, asr.KindAudio, "request exceeds 32 MB")
	}
	if _, ok := ctx.Deadline(); !ok {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, 2*time.Minute)
		defer cancel()
	}
	post, err := http.NewRequestWithContext(ctx, http.MethodPost, c.upload, &body)
	if err != nil {
		return asr.Result{}, asr.Errorf(ID, asr.KindConfig, "bad upload address")
	}
	post.Header.Set("Content-Type", form.FormDataContentType())
	post.Header.Set("Accept", "application/json")
	post.Header.Set("Authorization", "Bearer "+c.key)
	start := time.Now()
	resp, err := c.http.Do(post)
	if err != nil {
		return asr.Result{}, asr.NetError(ctx, ID, err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if err != nil {
		return asr.Result{}, asr.NetError(ctx, ID, err)
	}
	if resp.StatusCode/100 != 2 {
		code, msg := asr.ErrorBody(raw)
		return asr.Result{}, asr.HTTPError(ID, resp.StatusCode, code, msg)
	}
	var answer struct {
		Transcript      *string
		AudioDurationMS int64
	}
	if json.Unmarshal(raw, &answer) != nil || answer.Transcript == nil {
		return asr.Result{}, asr.Errorf(ID, asr.KindProtocol, "missing transcript in upload response")
	}
	return asr.Result{Text: *answer.Transcript, Model: c.model, Duration: time.Duration(answer.AudioDurationMS) * time.Millisecond, Latency: time.Since(start)}, nil
}

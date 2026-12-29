// Package elevenlabs transcribes completed recordings with Scribe.
package elevenlabs

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"mime/multipart"
	"net/http"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

const ID = "elevenlabs"

type Client struct {
	endpoint, model, key string
	http                 http.Client
}

// New receives the endpoint and model resolved from the speech preset.
func New(cfg asr.Config) (*Client, error) {
	key := strings.TrimSpace(cfg.Key)
	if key == "" {
		return nil, asr.Errorf(ID, asr.KindConfig, "no API key")
	}
	u, err := asr.CheckEndpoint(ID, cfg.Endpoint, "https")
	if err != nil {
		return nil, err
	}
	client := cfg.HTTPClient
	if client == nil {
		client = http.DefaultClient
	}
	c := &Client{endpoint: u.String(), model: cfg.Model, key: key, http: *client}
	// Go forwards custom headers on redirects, including xi-api-key.
	c.http.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	return c, nil
}

func (c *Client) Caps() asr.Caps { return asr.Caps{File: true} }

// Fields is shared by the desktop uploader and the keyboard's request plan.
func Fields(model, lang string) map[string]string {
	fields := map[string]string{"model_id": model, "tag_audio_events": "false"}
	code := strings.ToLower(strings.TrimSpace(lang))
	if i := strings.IndexAny(code, "-_"); i >= 0 {
		code = code[:i]
	}
	if len(code) == 2 || len(code) == 3 {
		fields["language_code"] = code
	}
	return fields
}

func (c *Client) Transcribe(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	// Bound the in-memory multipart body even for long recordings.
	res, err := asr.TranscribeInPieces(ctx, req, 25<<20, c.upload)
	return res, asr.HideKey(err, c.key)
}

func (c *Client) upload(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	audio, name := req.Audio, "recording.wav"
	switch req.Format {
	case "m4a", "mp3":
		name = "recording." + req.Format
	case "pcm":
		audio = asr.WAV(audio, req.SampleRate)
	}
	var buf bytes.Buffer
	form := multipart.NewWriter(&buf)
	for name, value := range Fields(c.model, req.Lang) {
		if err := form.WriteField(name, value); err != nil {
			return asr.Result{}, err
		}
	}
	file, err := form.CreateFormFile("file", name)
	if err != nil {
		return asr.Result{}, err
	}
	if _, err := file.Write(audio); err != nil {
		return asr.Result{}, err
	}
	if err := form.Close(); err != nil {
		return asr.Result{}, err
	}
	ctx, cancel := context.WithTimeout(ctx, 120*time.Second)
	defer cancel()
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, c.endpoint, &buf)
	if err != nil {
		return asr.Result{}, asr.Errorf(ID, asr.KindConfig, "bad endpoint")
	}
	request.Header.Set("Content-Type", form.FormDataContentType())
	request.Header.Set("xi-api-key", c.key)
	start := time.Now()
	resp, err := c.http.Do(request)
	if err != nil {
		return asr.Result{}, asr.NetError(ctx, ID, err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if err != nil {
		return asr.Result{}, asr.NetError(ctx, ID, err)
	}
	if resp.StatusCode/100 != 2 {
		var failure struct {
			Detail struct{ Status, Message string }
		}
		if json.Unmarshal(raw, &failure) == nil && failure.Detail.Message != "" {
			return asr.Result{}, asr.HTTPError(ID, resp.StatusCode, failure.Detail.Status, failure.Detail.Message)
		}
		code, msg := asr.ErrorBody(raw)
		return asr.Result{}, asr.HTTPError(ID, resp.StatusCode, code, msg)
	}
	var result struct {
		Text     *string `json:"text"`
		Language string  `json:"language_code"`
	}
	if json.Unmarshal(raw, &result) != nil || result.Text == nil {
		return asr.Result{}, asr.Errorf(ID, asr.KindProtocol, "missing transcript text")
	}
	return asr.Result{Text: strings.TrimSpace(*result.Text), Lang: result.Language, Model: c.model, Latency: time.Since(start)}, nil
}

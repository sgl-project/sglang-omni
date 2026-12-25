package soniox

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

// DefaultRESTEndpoint is Soniox's HTTP API base URL for fast async file transcription.
const DefaultRESTEndpoint = "https://api.soniox.com/v1"

var _ asr.FileTranscriber = (*Client)(nil)

// asyncModelFor maps a real-time Soniox model ID (e.g. "stt-rt-v6") to its
// corresponding fast async batch model ("stt-async-v6").
func asyncModelFor(model string) string {
	m := strings.TrimSpace(model)
	if m == "" {
		return "stt-async-v6"
	}
	if strings.HasPrefix(m, "stt-rt-") {
		return "stt-async-" + strings.TrimPrefix(m, "stt-rt-")
	}
	return m
}

func (c *Client) restBaseURL() string {
	if c.restEndpoint != "" {
		return strings.TrimRight(c.restEndpoint, "/")
	}
	if u, err := url.Parse(strings.TrimSpace(c.endpoint)); err == nil && u.Host != "" {
		host := strings.ToLower(u.Hostname())
		if host != "stt-rt.soniox.com" && host != "api.soniox.com" {
			scheme := "https"
			if strings.EqualFold(u.Scheme, "ws") || strings.EqualFold(u.Scheme, "http") {
				scheme = "http"
			}
			return scheme + "://" + u.Host + "/v1"
		}
	}
	return DefaultRESTEndpoint
}

// Transcribe runs Soniox's fast Async REST pipeline (upload WAV -> create async
// transcription -> poll -> fetch transcript -> delete remote artifacts) so saved
// recordings and History retries (including 1–5 min clips) complete in a few seconds
// instead of hitting the real-time WebSocket's ~1.2x real-time pacing limit.
func (c *Client) Transcribe(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	if len(req.Audio) == 0 {
		return asr.Result{}, asr.Errorf(ID, asr.KindConfig, "empty audio")
	}
	start := time.Now()
	rate := req.SampleRate
	if rate <= 0 {
		rate = asr.SampleRate
	}
	format := strings.ToLower(strings.TrimSpace(req.Format))
	uploadBytes := req.Audio
	filename := "audio.wav"
	var dur time.Duration
	switch format {
	case "", "wav":
		if len(req.Audio) > 44 {
			dur = asr.Duration(req.Audio[44:], rate)
		} else {
			dur = asr.Duration(req.Audio, rate)
		}
	case "pcm":
		uploadBytes = asr.WAV(req.Audio, rate)
		dur = asr.Duration(req.Audio, rate)
	default:
		// Preserve compressed containers (e.g. m4a/mp3/ogg/flac) verbatim with their real
		// extension so Soniox decodes them natively instead of wrapping them in a fake WAV header.
		filename = "audio." + format
		estSec := max(1, len(req.Audio)/4000)
		dur = time.Duration(estSec) * time.Second
	}

	httpClient := c.restClient
	if httpClient == nil {
		httpClient = &http.Client{Timeout: 60 * time.Second}
	}
	base := c.restBaseURL()
	model := asyncModelFor(c.model)

	// 1. Upload audio via multipart/form-data to /files.
	fileID, err := c.uploadFile(ctx, httpClient, base, filename, uploadBytes)
	if err != nil {
		return asr.Result{}, err
	}
	var txID string
	defer func() {
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			c.deleteResource(httpClient, base+"/files/"+fileID)
		}()
		if txID != "" {
			wg.Add(1)
			go func() {
				defer wg.Done()
				c.deleteResource(httpClient, base+"/transcriptions/"+txID)
			}()
		}
		wg.Wait()
	}()

	// 2. Create async transcription job.
	txID, err = c.createTranscription(ctx, httpClient, base, model, fileID, req)
	if err != nil {
		return asr.Result{}, err
	}

	// 3. Poll until completed or error.
	pollTimeout := max(60*time.Second, dur+30*time.Second)
	pollCtx, cancel := context.WithTimeout(ctx, pollTimeout)
	defer cancel()
	if err := c.waitForCompletion(pollCtx, httpClient, base, txID); err != nil {
		return asr.Result{}, err
	}

	// 4. Fetch final transcript text.
	text, err := c.fetchTranscript(ctx, httpClient, base, txID)
	if err != nil {
		return asr.Result{}, err
	}

	return asr.Result{
		Text:     strings.TrimSpace(text),
		Model:    model,
		Duration: dur,
		Latency:  time.Since(start),
	}, nil
}

func (c *Client) uploadFile(ctx context.Context, client *http.Client, base, filename string, data []byte) (string, error) {
	var body bytes.Buffer
	w := multipart.NewWriter(&body)
	if strings.TrimSpace(filename) == "" {
		filename = "audio.wav"
	}
	part, err := w.CreateFormFile("file", filename)
	if err != nil {
		return "", asr.Errorf(ID, asr.KindConfig, "multipart: %v", err)
	}
	if _, err := part.Write(data); err != nil {
		return "", asr.Errorf(ID, asr.KindConfig, "multipart write: %v", err)
	}
	if err := w.Close(); err != nil {
		return "", asr.Errorf(ID, asr.KindConfig, "multipart close: %v", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/files", &body)
	if err != nil {
		return "", asr.Errorf(ID, asr.KindConfig, "build upload request: %v", err)
	}
	req.Header.Set("Authorization", "Bearer "+c.key)
	req.Header.Set("Content-Type", w.FormDataContentType())

	resp, err := client.Do(req)
	if err != nil {
		return "", asr.HideKey(asr.NetError(ctx, ID, err), c.key)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", asr.HideKey(asr.HTTPError(ID, resp.StatusCode, "", strings.TrimSpace(string(raw))), c.key)
	}
	var out struct {
		ID string `json:"id"`
	}
	if err := json.Unmarshal(raw, &out); err != nil || strings.TrimSpace(out.ID) == "" {
		return "", asr.Errorf(ID, asr.KindProtocol, "soniox upload returned no file id")
	}
	return out.ID, nil
}

func (c *Client) createTranscription(ctx context.Context, client *http.Client, base, model, fileID string, req asr.FileRequest) (string, error) {
	type payload struct {
		Model               string         `json:"model"`
		FileID              string         `json:"file_id"`
		LanguageHints       []string       `json:"language_hints,omitempty"`
		LanguageHintsStrict bool           `json:"language_hints_strict,omitempty"`
		Context             *contextConfig `json:"context,omitempty"`
	}
	p := payload{
		Model:  model,
		FileID: fileID,
	}
	if langs := resolveLanguageHints(req.Lang, req.LanguageHints); len(langs) > 0 {
		p.LanguageHints = langs
		p.LanguageHintsStrict = true
	}
	var terms []string
	seen := map[string]bool{}
	for _, h := range req.Hints {
		h = strings.TrimSpace(h)
		if h == "" || seen[h] {
			continue
		}
		seen[h] = true
		terms = append(terms, h)
	}
	prompt := strings.TrimSpace(req.Prompt)
	if len(terms) > 0 || prompt != "" {
		p.Context = &contextConfig{Terms: terms, Text: prompt}
	}
	b, err := json.Marshal(p)
	if err != nil {
		return "", asr.Errorf(ID, asr.KindConfig, "marshal create request: %v", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/transcriptions", bytes.NewReader(b))
	if err != nil {
		return "", asr.Errorf(ID, asr.KindConfig, "build create request: %v", err)
	}
	httpReq.Header.Set("Authorization", "Bearer "+c.key)
	httpReq.Header.Set("Content-Type", "application/json")

	resp, err := client.Do(httpReq)
	if err != nil {
		return "", asr.HideKey(asr.NetError(ctx, ID, err), c.key)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", asr.HideKey(asr.HTTPError(ID, resp.StatusCode, "", strings.TrimSpace(string(raw))), c.key)
	}
	var out struct {
		ID string `json:"id"`
	}
	if err := json.Unmarshal(raw, &out); err != nil || strings.TrimSpace(out.ID) == "" {
		return "", asr.Errorf(ID, asr.KindProtocol, "soniox create returned no transcription id")
	}
	return out.ID, nil
}

func (c *Client) waitForCompletion(ctx context.Context, client *http.Client, base, txID string) error {
	ticker := time.NewTicker(300 * time.Millisecond)
	defer ticker.Stop()

	for {
		httpReq, err := http.NewRequestWithContext(ctx, http.MethodGet, base+"/transcriptions/"+txID, nil)
		if err != nil {
			return asr.Errorf(ID, asr.KindConfig, "build status request: %v", err)
		}
		httpReq.Header.Set("Authorization", "Bearer "+c.key)
		resp, err := client.Do(httpReq)
		if err != nil {
			return asr.HideKey(asr.NetError(ctx, ID, err), c.key)
		}
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		resp.Body.Close()
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			return asr.HideKey(asr.HTTPError(ID, resp.StatusCode, "", strings.TrimSpace(string(raw))), c.key)
		}
		var out struct {
			Status       string `json:"status"`
			ErrorType    string `json:"error_type"`
			ErrorMessage string `json:"error_message"`
		}
		if err := json.Unmarshal(raw, &out); err != nil {
			return asr.Errorf(ID, asr.KindProtocol, "parse status: %v", err)
		}
		switch out.Status {
		case "completed":
			return nil
		case "error":
			msg := strings.TrimSpace(out.ErrorMessage)
			if msg == "" {
				msg = "soniox transcription failed"
			}
			return asr.HideKey(asr.HTTPError(ID, http.StatusBadGateway, out.ErrorType, msg), c.key)
		}
		select {
		case <-ctx.Done():
			return &asr.Error{Kind: asr.KindNetwork, Provider: ID, Detail: "timed out waiting for async transcript", Retryable: true, Err: ctx.Err()}
		case <-ticker.C:
		}
	}
}

func (c *Client) fetchTranscript(ctx context.Context, client *http.Client, base, txID string) (string, error) {
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodGet, base+"/transcriptions/"+txID+"/transcript", nil)
	if err != nil {
		return "", asr.Errorf(ID, asr.KindConfig, "build transcript request: %v", err)
	}
	httpReq.Header.Set("Authorization", "Bearer "+c.key)
	resp, err := client.Do(httpReq)
	if err != nil {
		return "", asr.HideKey(asr.NetError(ctx, ID, err), c.key)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", asr.HideKey(asr.HTTPError(ID, resp.StatusCode, "", strings.TrimSpace(string(raw))), c.key)
	}
	var out struct {
		Text   string        `json:"text"`
		Tokens []serverToken `json:"tokens"`
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		return "", asr.Errorf(ID, asr.KindProtocol, "parse transcript: %v", err)
	}
	if s := strings.TrimSpace(out.Text); s != "" {
		return s, nil
	}
	var b strings.Builder
	for _, tok := range out.Tokens {
		if !isControlToken(tok.Text) {
			b.WriteString(tok.Text)
		}
	}
	return fmt.Sprintf("%s", strings.TrimSpace(b.String())), nil
}

func (c *Client) deleteResource(client *http.Client, url string) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodDelete, url, nil)
	if err != nil {
		return
	}
	req.Header.Set("Authorization", "Bearer "+c.key)
	resp, err := client.Do(req)
	if err == nil {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		resp.Body.Close()
	}
}

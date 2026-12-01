package llm

import (
	"context"
	"time"
)

func (c *Client) CleanupMode() CleanupMode {
	if policy, ok := c.Backend.(CleanupPolicy); ok {
		return policy.CleanupMode()
	}
	return CleanupSpeculative
}

func (o *OpenAI) CleanupMode() CleanupMode {
	if o.CanPrefillPrefix() {
		return CleanupPrefill
	}
	if o.preset.ID == "deepseek" {
		return CleanupChunks
	}
	return CleanupSpeculative
}

func (o *OpenAI) CanPrefillPrefix() bool {
	return o.preset.PrefixPrefill && !o.responsesAPI() && !o.messagesAPI() && !o.preset.SignIn
}

func (o *OpenAI) PrefillPrefix(ctx context.Context, req Request) (Response, error) {
	req.PrefillOnly = true
	req.OnDelta, req.RetryPrivateStream = nil, nil
	return o.Chat(ctx, req)
}

func (c *Client) CanPrefillPrefix() bool {
	backend, ok := c.Backend.(PrefixPrefiller)
	return ok && backend.CanPrefillPrefix()
}

// PrefillPrefix is a single, metered attempt. An optional cache warm-up must
// never retry into extra billed work or fall back to ordinary generation.
func (c *Client) PrefillPrefix(ctx context.Context, req Request) (Response, error) {
	backend, ok := c.Backend.(PrefixPrefiller)
	if !ok || !backend.CanPrefillPrefix() {
		return Response{}, newErr(CodeConfig, "field", "prefix prefill")
	}
	timeout := req.Timeout
	if timeout <= 0 {
		timeout = c.Timeout
	}
	if timeout <= 0 {
		timeout = DefaultTimeout
	}
	req.Timeout = timeout
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	start := time.Now()
	resp, err := backend.PrefillPrefix(ctx, req)
	if err == nil && (resp.Text != "" || resp.Usage.CompletionTokens > 0) {
		err = newErr(CodeBadResponse, "provider", c.Backend.Info().ID, "detail", "prefix prefill generated output")
	}
	if err == nil && resp.Usage.TotalTokens == 0 {
		resp.Usage = estimateUsage(req.Messages, resp.Text)
	}
	resp.Text = "" // a cache warm-up is never an answer the app can adopt
	resp.Attempts = 1
	resp.RateLimited = Code(err) == CodeRateLimited
	c.Meter.record(c.Backend.Info().ID, req, resp, err, time.Since(start))
	return resp, err
}

package llm

import (
	"context"
)

// PromptPrefiller is a model on a server that can be asked to read a
// whole prompt without answering (max_tokens 0), so that the server's
// prefix cache holds it: a later chat that starts the same way reads that
// much from the cache instead of reading it again. Unlike Prefiller, the
// last message counts too: it is the text read so far.
//
// Whether a server honours it is CheckPrefill's to find out: some take
// max_tokens 0 for "no limit" and answer in full.
type PromptPrefiller interface {
	PrefillPrompt(ctx context.Context, req Request) (Usage, error)
}

// PromptPrefillCapability separates a client wrapper from a backend that
// can send a prefill-only request at all.
type PromptPrefillCapability interface {
	CanPrefillPrompt() bool
}

// CheckPrefill asks b to read a short prompt without answering. ok: the
// server answered nothing. Not ok with a nil error: it cannot prefill
// (it answered anyway, or refused the request as a bad one). An error:
// the check could not tell (the server is down, the key is wrong).
func CheckPrefill(ctx context.Context, b PromptPrefiller) (ok bool, err error) {
	ctx, cancel := context.WithTimeout(ctx, ProbeTimeout)
	defer cancel()
	_, err = b.PrefillPrompt(ctx, Request{
		Messages: []Message{{Role: System, Content: "Reply with: ok"}, {Role: User, Content: "ok?"}},
		Timeout:  ProbeTimeout,
	})
	switch {
	case err == nil:
		return true, nil
	case Code(err) == CodeUnsupported, Code(err) == CodeBadRequest:
		return false, nil
	}
	return false, ctxErr(ctx, "", err, ProbeTimeout)
}

// CanPrefillPrompt: only the chat completions API of a server reached
// with a key or none (not the Responses or Messages API, which cache at
// marked places, nor a signed-in service) takes max_tokens 0.
func (o *OpenAI) CanPrefillPrompt() bool {
	return !o.responsesAPI() && !o.messagesAPI() && !o.preset.SignIn
}

// PrefillPrompt sends req as Chat would, without streaming and with
// max_tokens 0: the server reads the prompt into its prefix cache and
// answers nothing. The body is the one Chat sends for req (the same
// thinking, the same Extra Body), as anything that changes the prompt's
// rendering would leave the cache unused. A server that answers anyway
// is a CodeUnsupported error, its usage returned.
func (o *OpenAI) PrefillPrompt(ctx context.Context, req Request) (Usage, error) {
	usage, err := o.prefillPrompt(ctx, req)
	return usage, o.scrub(err)
}

func (o *OpenAI) prefillPrompt(ctx context.Context, req Request) (Usage, error) {
	if !o.CanPrefillPrompt() {
		return Usage{}, newErr(CodeUnsupported, "provider", o.preset.ID, "feature", "prefill")
	}
	model := req.Model
	if model == "" {
		model = o.preset.DefaultModel
	}
	if model == "" {
		return Usage{}, newErr(CodeConfig, "provider", o.preset.ID, "field", "model")
	}
	if o.key == "" && !o.preset.KeyOptional {
		return Usage{}, newErr(CodeNoKey, "provider", o.preset.ID)
	}
	if ctx.Err() != nil {
		return Usage{}, ctxErr(ctx, o.preset.ID, ctx.Err(), req.Timeout)
	}
	timeout := req.Timeout
	if timeout <= 0 {
		timeout = DefaultTimeout
	}
	req.OnDelta, req.Images, req.Format, req.Schema = nil, nil, FormatText, nil
	b := o.body(req, model, false, false, len(o.preset.ExtraBody) > 0)
	delete(b, "max_completion_tokens")
	b["max_tokens"] = 0
	resp, err := o.send(ctx, o.preset.BaseURL+o.path(), b, model, timeout)
	if err != nil {
		return Usage{}, err
	}
	defer resp.Body.Close()
	out, err := o.readOne(ctx, resp.Body, timeout)
	if err != nil {
		return Usage{}, err
	}
	if out.Text != "" || out.Usage.CompletionTokens > 0 {
		return out.Usage, newErr(CodeUnsupported, "provider", o.preset.ID, "feature", "prefill", "detail", "the server answered")
	}
	return out.Usage, nil
}

// PrefillPrompt passes req to the backend when it is a PromptPrefiller
// (without retries: a prefill that fails is not worth waiting for).
func (c *Client) PrefillPrompt(ctx context.Context, req Request) (Usage, error) {
	if p, ok := c.Backend.(PromptPrefiller); ok && c.CanPrefillPrompt() {
		return p.PrefillPrompt(ctx, req)
	}
	return Usage{}, newErr(CodeUnsupported, "feature", "prefill")
}

// CanPrefillPrompt reports whether the backend can send a prefill-only
// request.
func (c *Client) CanPrefillPrompt() bool {
	p, ok := c.Backend.(PromptPrefiller)
	if !ok {
		return false
	}
	if capability, ok := p.(PromptPrefillCapability); ok {
		return capability.CanPrefillPrompt()
	}
	return true
}

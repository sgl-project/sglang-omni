// Package providerauth implements vendor-specific OAuth PKCE token/key
// exchanges layered on top of internal/oauthpkce.
//
// Imports: oauthpkce.
package providerauth

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

const defaultOpenRouterTimeout = 20 * time.Second

const (
	// CredentialKindAPIKey indicates the auth flow returns a reusable API key.
	CredentialKindAPIKey = "api_key"
	// CredentialKindOAuthSession indicates the auth flow returns an encoded OAuth session item.
	CredentialKindOAuthSession = "oauth_session"
)

// OpenRouterEndpoints holds OpenRouter's OAuth PKCE URLs.
type OpenRouterEndpoints struct {
	Authorize string
	Keys      string
}

// OpenRouter is OpenRouter's production OAuth PKCE service.
var OpenRouter = OpenRouterEndpoints{
	Authorize: "https://openrouter.ai/auth",
	Keys:      "https://openrouter.ai/api/v1/auth/keys",
}

// OpenRouterKeyResult is the exchanged user-scoped OpenRouter API key.
type OpenRouterKeyResult struct {
	Key    string
	UserID string
}

// OpenRouterAuthorizeURL builds the OpenRouter PKCE authorization URL.
// It embeds state in the callback path (/auth/callback/<state>) so CSRF
// protection works even though OpenRouter does not echo a state query param.
func OpenRouterAuthorizeURL(ep OpenRouterEndpoints, callbackBaseURL, state, challenge string) string {
	authURL := strings.TrimSpace(ep.Authorize)
	if authURL == "" {
		authURL = OpenRouter.Authorize
	}
	cb := strings.TrimRight(strings.TrimSpace(callbackBaseURL), "/")
	if state != "" && !strings.HasSuffix(cb, "/"+state) {
		cb = cb + "/" + state
	}
	q := url.Values{
		"callback_url":          {cb},
		"code_challenge":        {challenge},
		"code_challenge_method": {"S256"},
	}
	return authURL + "?" + q.Encode()
}

// ExchangeOpenRouterCode trades a PKCE authorization code for a user-scoped
// OpenRouter API key. Errors never include the code verifier or returned key.
func ExchangeOpenRouterCode(ctx context.Context, client *http.Client, ep OpenRouterEndpoints, code, verifier string) (OpenRouterKeyResult, error) {
	if client == nil {
		client = http.DefaultClient
	}
	keysURL := strings.TrimSpace(ep.Keys)
	if keysURL == "" {
		keysURL = OpenRouter.Keys
	}
	if strings.TrimSpace(code) == "" {
		return OpenRouterKeyResult{}, fmt.Errorf("openrouter sign-in: missing authorization code")
	}
	if strings.TrimSpace(verifier) == "" {
		return OpenRouterKeyResult{}, fmt.Errorf("openrouter sign-in: missing PKCE verifier")
	}

	payload, err := json.Marshal(map[string]string{
		"code":                  strings.TrimSpace(code),
		"code_verifier":         strings.TrimSpace(verifier),
		"code_challenge_method": "S256",
	})
	if err != nil {
		return OpenRouterKeyResult{}, fmt.Errorf("openrouter sign-in: marshal request: %w", err)
	}

	if ctx == nil {
		ctx = context.Background()
	}
	if _, hasDeadline := ctx.Deadline(); !hasDeadline {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, defaultOpenRouterTimeout)
		defer cancel()
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, keysURL, bytes.NewReader(payload))
	if err != nil {
		return OpenRouterKeyResult{}, fmt.Errorf("openrouter sign-in: invalid endpoint")
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")

	resp, err := client.Do(req)
	if err != nil {
		return OpenRouterKeyResult{}, fmt.Errorf("openrouter sign-in: network error: %w", err)
	}
	defer resp.Body.Close()

	raw, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return OpenRouterKeyResult{}, fmt.Errorf("openrouter sign-in: read response failed")
	}
	if resp.StatusCode/100 != 2 {
		return OpenRouterKeyResult{}, fmt.Errorf("openrouter sign-in: exchange failed (status=%d)", resp.StatusCode)
	}

	var out struct {
		Key    string `json:"key"`
		UserID string `json:"user_id"`
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		return OpenRouterKeyResult{}, fmt.Errorf("openrouter sign-in: invalid response JSON")
	}
	out.Key = strings.TrimSpace(out.Key)
	if out.Key == "" {
		return OpenRouterKeyResult{}, fmt.Errorf("openrouter sign-in: response missing key")
	}
	return OpenRouterKeyResult{
		Key:    out.Key,
		UserID: strings.TrimSpace(out.UserID),
	}, nil
}

// Package oauthpkce provides shared, vendor-neutral OAuth 2.0 PKCE (S256),
// RFC 8252 loopback callback listeners, and manual callback URL parsing for
// Voxt across macOS, Windows, and iOS.
//
// Imports: nothing internal.
package oauthpkce

import (
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"errors"
	"fmt"
	"net/url"
	"strings"
)

// Challenge holds one generated OAuth PKCE S256 session set.
type Challenge struct {
	Verifier  string
	Challenge string
	State     string
	Nonce     string
}

// CallbackResult captures standard OAuth callback parameters including
// OpenAI's dynamically issued client_id.
type CallbackResult struct {
	Code             string
	State            string
	ClientID         string
	Scope            string
	Error            string
	ErrorDescription string
}

// NewChallenge generates a cryptographically random PKCE S256 verifier,
// derived challenge, OAuth state, and OIDC nonce.
func NewChallenge() (Challenge, error) {
	verifier, err := randomURLSafe(48)
	if err != nil {
		return Challenge{}, err
	}
	state, err := randomURLSafe(24)
	if err != nil {
		return Challenge{}, err
	}
	nonce, err := randomURLSafe(24)
	if err != nil {
		return Challenge{}, err
	}
	sum := sha256.Sum256([]byte(verifier))
	return Challenge{
		Verifier:  verifier,
		Challenge: base64.RawURLEncoding.EncodeToString(sum[:]),
		State:     state,
		Nonce:     nonce,
	}, nil
}

// NewHostID generates an RFC 4122 UUID v4 formatted as "urn:uuid:...".
func NewHostID() (string, error) {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", err
	}
	b[6] = (b[6] & 0x0f) | 0x40
	b[8] = (b[8] & 0x3f) | 0x80
	return fmt.Sprintf("urn:uuid:%08x-%04x-%04x-%04x-%012x",
		b[0:4], b[4:6], b[6:8], b[8:10], b[10:16]), nil
}

func randomURLSafe(n int) (string, error) {
	b := make([]byte, n)
	if _, err := rand.Read(b); err != nil {
		return "", err
	}
	return base64.RawURLEncoding.EncodeToString(b), nil
}

// ParseCallbackInput extracts OAuth callback fields from a full callback URL
// (including path-embedded state like /auth/callback/<state>?code=...), a raw
// query string, code#state, or a bare authorization code.
func ParseCallbackInput(raw, expectedState string) (CallbackResult, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return CallbackResult{}, errors.New("paste the callback URL or authorization code")
	}
	var res CallbackResult
	if strings.Contains(trimmed, "://") {
		u, err := url.Parse(trimmed)
		if err != nil {
			return CallbackResult{}, fmt.Errorf("invalid callback URL: %w", err)
		}
		q := u.Query()
		res.Code = strings.TrimSpace(q.Get("code"))
		res.State = strings.TrimSpace(q.Get("state"))
		res.ClientID = strings.TrimSpace(q.Get("client_id"))
		res.Scope = strings.TrimSpace(q.Get("scope"))
		res.Error = strings.TrimSpace(q.Get("error"))
		res.ErrorDescription = strings.TrimSpace(q.Get("error_description"))
		// Support providers that embed state as the trailing path segment
		// (e.g. /auth/callback/<state>?code=...).
		if res.State == "" {
			if idx := strings.Index(u.Path, "/auth/callback/"); idx >= 0 {
				tail := strings.Trim(u.Path[idx+len("/auth/callback/"):], "/")
				if tail != "" && !strings.Contains(tail, "/") {
					res.State = tail
				}
			}
		}
	} else if strings.Contains(trimmed, "code=") || strings.Contains(trimmed, "error=") {
		q, err := url.ParseQuery(strings.TrimPrefix(trimmed, "?"))
		if err == nil {
			res.Code = strings.TrimSpace(q.Get("code"))
			res.State = strings.TrimSpace(q.Get("state"))
			res.ClientID = strings.TrimSpace(q.Get("client_id"))
			res.Scope = strings.TrimSpace(q.Get("scope"))
			res.Error = strings.TrimSpace(q.Get("error"))
			res.ErrorDescription = strings.TrimSpace(q.Get("error_description"))
		}
	} else if parts := strings.SplitN(trimmed, "#", 2); len(parts) == 2 {
		res.Code = strings.TrimSpace(parts[0])
		res.State = strings.TrimSpace(parts[1])
	} else {
		res.Code = trimmed
	}

	errMsg := res.ErrorDescription
	if errMsg == "" {
		errMsg = res.Error
	}
	if errMsg != "" {
		return res, fmt.Errorf("authorization failed: %s", errMsg)
	}
	if res.Code == "" {
		return res, errors.New("callback does not contain an authorization code")
	}
	if expectedState != "" && res.State != "" && res.State != expectedState {
		return res, errors.New("OAuth state mismatch")
	}
	return res, nil
}

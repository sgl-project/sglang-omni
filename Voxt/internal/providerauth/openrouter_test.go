package providerauth

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"time"
)

func TestOpenRouterAuthorizeURL(t *testing.T) {
	raw := OpenRouterAuthorizeURL(OpenRouter, "http://127.0.0.1:49152/auth/callback", "st-or-1", "ch-or-1")
	u, err := url.Parse(raw)
	if err != nil {
		t.Fatalf("parse url: %v", err)
	}
	if u.Scheme+"://"+u.Host+u.Path != OpenRouter.Authorize {
		t.Fatalf("authorize endpoint = %s", u.Scheme+"://"+u.Host+u.Path)
	}
	q := u.Query()
	if q.Get("callback_url") != "http://127.0.0.1:49152/auth/callback/st-or-1" {
		t.Fatalf("callback_url = %q", q.Get("callback_url"))
	}
	if q.Get("code_challenge") != "ch-or-1" || q.Get("code_challenge_method") != "S256" {
		t.Fatalf("unexpected PKCE params: %+v", q)
	}
}

func TestExchangeOpenRouterCode(t *testing.T) {
	var gotBody map[string]string
	var status = http.StatusOK
	var respPayload any = map[string]any{"key": "sk-or-v1-fake-001", "user_id": "user_123"}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/api/v1/auth/keys" {
			http.NotFound(w, r)
			return
		}
		_ = json.NewDecoder(r.Body).Decode(&gotBody)
		w.WriteHeader(status)
		_ = json.NewEncoder(w).Encode(respPayload)
	}))
	defer srv.Close()

	ep := OpenRouterEndpoints{Authorize: srv.URL + "/auth", Keys: srv.URL + "/api/v1/auth/keys"}
	res, err := ExchangeOpenRouterCode(context.Background(), srv.Client(), ep, "or-code-1", "secret-verifier-xyz")
	if err != nil {
		t.Fatalf("ExchangeOpenRouterCode: %v", err)
	}
	if res.Key != "sk-or-v1-fake-001" || res.UserID != "user_123" {
		t.Fatalf("unexpected result: %+v", res)
	}
	if gotBody["code"] != "or-code-1" || gotBody["code_verifier"] != "secret-verifier-xyz" || gotBody["code_challenge_method"] != "S256" {
		t.Fatalf("unexpected body: %+v", gotBody)
	}

	// Error cases must not leak verifier or key.
	status = http.StatusBadRequest
	respPayload = map[string]any{"error": "invalid code secret-verifier-xyz"}
	if _, err := ExchangeOpenRouterCode(context.Background(), srv.Client(), ep, "bad", "secret-verifier-xyz"); err == nil {
		t.Fatalf("expected error on 400")
	} else if strings.Contains(err.Error(), "secret-verifier-xyz") {
		t.Fatalf("error leaked verifier: %v", err)
	}

	status = http.StatusOK
	respPayload = map[string]any{"user_id": "user_123"}
	if _, err := ExchangeOpenRouterCode(context.Background(), srv.Client(), ep, "ok", "secret-verifier-xyz"); err == nil {
		t.Fatalf("expected error on missing key")
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestExchangeOpenRouterCodeAppliesDefaultTimeout(t *testing.T) {
	var sawDeadline bool
	var remaining time.Duration
	client := &http.Client{
		// Timeout: 0 mirrors sharedHTTPClient on iOS.
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if dl, ok := r.Context().Deadline(); ok {
				sawDeadline = true
				remaining = time.Until(dl)
			}
			return &http.Response{
				StatusCode: http.StatusOK,
				Body:       io.NopCloser(bytes.NewBufferString(`{"key":"sk-or-ok","user_id":"u1"}`)),
				Header:     make(http.Header),
			}, nil
		}),
	}
	res, err := ExchangeOpenRouterCode(context.Background(), client, OpenRouterEndpoints{
		Authorize: "https://openrouter.ai/auth",
		Keys:      "https://openrouter.ai/api/v1/auth/keys",
	}, "code-1", "verifier-1")
	if err != nil || res.Key != "sk-or-ok" {
		t.Fatalf("ExchangeOpenRouterCode failed: res=%+v err=%v", res, err)
	}
	if !sawDeadline {
		t.Fatalf("expected ExchangeOpenRouterCode to attach a default context deadline when caller passed context.Background()")
	}
	if remaining <= 0 || remaining > 25*time.Second {
		t.Fatalf("unexpected default deadline remaining=%v, want (0, 25s]", remaining)
	}
}

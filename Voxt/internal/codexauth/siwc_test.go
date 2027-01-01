package codexauth

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"time"
)

func TestAuthorizeSIWCURLFirstAndReauth(t *testing.T) {
	s := NewSession(Config{
		Store:     &memStore{},
		Endpoints: OpenAISIWC,
		Mode:      ModeSIWC,
		AppName:   "Voxt",
		HostID:    "urn:uuid:11111111-2222-4333-8444-555555555555",
	})

	firstRaw := s.AuthorizeSIWCURL("http://127.0.0.1:49152/auth/callback", "st-1", "ch-1", "nonce-1", "", true)
	u1, err := url.Parse(firstRaw)
	if err != nil {
		t.Fatalf("parse first URL: %v", err)
	}
	if u1.Scheme+"://"+u1.Host+u1.Path != OpenAISIWC.Authorize {
		t.Fatalf("authorize endpoint = %s, want %s", u1.Scheme+"://"+u1.Host+u1.Path, OpenAISIWC.Authorize)
	}
	q1 := u1.Query()
	for k, want := range map[string]string{
		"response_type":         "code",
		"client_id":             DynamicAgentClientID,
		"redirect_uri":          "http://127.0.0.1:49152/auth/callback",
		"scope":                 SIWCScope,
		"resource":              SIWCResource,
		"state":                 "st-1",
		"nonce":                 "nonce-1",
		"code_challenge":        "ch-1",
		"code_challenge_method": "S256",
		"ext_agent_host_id":     "urn:uuid:11111111-2222-4333-8444-555555555555",
		"agent_name_hint":       "Voxt",
		"prompt":                "login",
	} {
		if q1.Get(k) != want {
			t.Errorf("first %s = %q, want %q", k, q1.Get(k), want)
		}
	}
	if q1.Get("originator") != "" || q1.Get("codex_cli_simplified_flow") != "" {
		t.Errorf("SIWC URL must not impersonate Codex CLI: %s", firstRaw)
	}

	// Re-auth with issued client_id must reuse it and omit agent_name_hint.
	reauthRaw := s.AuthorizeSIWCURL("http://127.0.0.1:49152/auth/callback", "st-2", "ch-2", "nonce-2", "oaiapp_abc123", false)
	u2, err := url.Parse(reauthRaw)
	if err != nil {
		t.Fatalf("parse reauth URL: %v", err)
	}
	q2 := u2.Query()
	if q2.Get("client_id") != "oaiapp_abc123" {
		t.Errorf("reauth client_id = %q, want oaiapp_abc123", q2.Get("client_id"))
	}
	if q2.Get("agent_name_hint") != "" {
		t.Errorf("reauth must omit agent_name_hint, got %q", q2.Get("agent_name_hint"))
	}
	if q2.Get("ext_agent_host_id") != "urn:uuid:11111111-2222-4333-8444-555555555555" {
		t.Errorf("reauth lost ext_agent_host_id: %q", q2.Get("ext_agent_host_id"))
	}
	if q2.Get("prompt") != "" {
		t.Errorf("reauth prompt = %q, want empty", q2.Get("prompt"))
	}
}

func TestSIWCExchangeRefreshAndLegacyCompat(t *testing.T) {
	var seenForms []url.Values
	var seenCT []string
	var callCount int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/accounts/oauth/token" {
			http.NotFound(w, r)
			return
		}
		seenCT = append(seenCT, r.Header.Get("Content-Type"))
		_ = r.ParseForm()
		seenForms = append(seenForms, r.PostForm)
		callCount++
		rt := fakeRefresh
		if callCount > 1 {
			rt = fakeRefresh2
		}
		grant(w, accessJWT(time.Now().Add(time.Hour)), rt, "siwc@example.com")
	}))
	defer srv.Close()

	store := &memStore{}
	s := NewSession(Config{
		Store:     store,
		Endpoints: Endpoints{Authorize: srv.URL + "/api/accounts/authorize", Token: srv.URL + "/api/accounts/oauth/token"},
		Mode:      ModeSIWC,
		AppName:   "Voxt",
		HostID:    "urn:uuid:aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee",
	})

	// Reject placeholder dynamic_agent_client on token exchange.
	if _, err := s.ExchangeCodeWithClient(context.Background(), "code-1", "http://127.0.0.1:49152/auth/callback", "ver-1", DynamicAgentClientID); err == nil {
		t.Fatalf("expected error when exchanging with placeholder dynamic_agent_client")
	}
	if _, err := s.ExchangeCodeWithClient(context.Background(), "code-1", "http://127.0.0.1:49152/auth/callback", "ver-1", ""); err == nil {
		t.Fatalf("expected error when exchanging SIWC with empty issued client_id")
	}

	email, err := s.ExchangeCodeWithClient(context.Background(), "code-1", "http://127.0.0.1:49152/auth/callback", "ver-1", "oaiapp_issued_1")
	if err != nil || email != "siwc@example.com" {
		t.Fatalf("ExchangeCodeWithClient: email=%q err=%v", email, err)
	}
	if len(seenForms) != 1 {
		t.Fatalf("expected 1 exchange form, got %d", len(seenForms))
	}
	f0 := seenForms[0]
	if !strings.HasPrefix(seenCT[0], "application/x-www-form-urlencoded") {
		t.Fatalf("exchange content-type = %q", seenCT[0])
	}
	if f0.Get("client_id") != "oaiapp_issued_1" || f0.Get("resource") != SIWCResource || f0.Get("grant_type") != "authorization_code" {
		t.Fatalf("unexpected exchange form: %+v", f0)
	}

	item := store.value()
	if !IsSIWC(item) || Mode(item) != ModeSIWC {
		t.Fatalf("expected SIWC stored item, got mode=%q", Mode(item))
	}
	if IssuedClientID(item) != "oaiapp_issued_1" {
		t.Fatalf("IssuedClientID = %q", IssuedClientID(item))
	}
	if HostID(item) != "urn:uuid:aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee" {
		t.Fatalf("HostID = %q", HostID(item))
	}
	if TokenEndpoint(item) != srv.URL+"/api/accounts/oauth/token" {
		t.Fatalf("TokenEndpoint = %q", TokenEndpoint(item))
	}

	// Reload from persisted item in a fresh session and force refresh.
	reloaded := NewSession(Config{Store: store, HTTP: func() *http.Client { return srv.Client() }})
	cred, err := reloaded.Token(context.Background(), "")
	if err != nil {
		t.Fatalf("reloaded SIWC Token: %v", err)
	}
	if cred.Mode != ModeSIWC || cred.BaseURL != SIWCAPIBaseURL {
		t.Fatalf("unexpected SIWC cred: %+v", cred)
	}
	if len(seenForms) != 2 {
		t.Fatalf("expected 2 token requests (exchange + refresh), got %d", len(seenForms))
	}
	f1 := seenForms[1]
	if !strings.HasPrefix(seenCT[1], "application/x-www-form-urlencoded") {
		t.Fatalf("refresh content-type = %q", seenCT[1])
	}
	if f1.Get("grant_type") != "refresh_token" || f1.Get("client_id") != "oaiapp_issued_1" || f1.Get("resource") != SIWCResource {
		t.Fatalf("unexpected refresh form: %+v", f1)
	}
	rotated := store.value()
	if !IsSIWC(rotated) || IssuedClientID(rotated) != "oaiapp_issued_1" || HostID(rotated) != "urn:uuid:aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee" {
		t.Fatalf("refresh lost SIWC metadata")
	}

	// Legacy non-SIWC item without m:"siwc"/cid is rejected as signed out without network calls.
	legacySrv := newAuthServer(t)
	legacySrv.reply = func(w http.ResponseWriter, r *http.Request) {
		t.Fatal("legacy non-SIWC item must never hit the token endpoint")
	}
	legacyRaw, _ := json.Marshal(map[string]string{"r": fakeRefresh, "a": "acct-legacy", "e": "legacy@example.com"})
	legacyItem := base64.RawURLEncoding.EncodeToString(legacyRaw)
	if IsSIWC(legacyItem) || Mode(legacyItem) != "" || IssuedClientID(legacyItem) != "" {
		t.Fatalf("legacy item misclassified as SIWC")
	}
	legacyStore := &memStore{v: legacyItem}
	legacySess := session(t, legacySrv, legacyStore)
	if _, err := legacySess.Token(context.Background(), ""); !errors.Is(err, ErrSignedOut) {
		t.Fatalf("expected ErrSignedOut for legacy item, got %v", err)
	}
	if f, r := legacySrv.calls(); f+r != 0 {
		t.Fatalf("expected 0 calls for legacy item, got forms=%d refreshes=%d", f, r)
	}
}

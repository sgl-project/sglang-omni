package voxtcore

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/codexauth"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providerauth"
)

func TestCodexAuthStartSIWCAndReauth(t *testing.T) {
	hostID := "urn:uuid:11111111-2222-4333-8444-555555555555"
	res, err := codexAuthStart(CodexAuthStartRequest{
		PromptLogin: true,
		HostID:      hostID,
		AppName:     "Voxt",
	}, nil)
	if err != nil {
		t.Fatalf("codexAuthStart: %v", err)
	}
	defer codexAuthCancel(CodexAuthCancelRequest{SessionID: res.SessionID})

	if res.Mode != codexauth.ModeSIWC || res.HostID != hostID {
		t.Fatalf("unexpected start metadata: %+v", res)
	}
	u, err := url.Parse(res.AuthorizeURL)
	if err != nil {
		t.Fatalf("parse authorizeURL: %v", err)
	}
	if u.Scheme+"://"+u.Host+u.Path != codexauth.OpenAISIWC.Authorize {
		t.Fatalf("authorize endpoint = %s", u.Scheme+"://"+u.Host+u.Path)
	}
	q := u.Query()
	if q.Get("client_id") != codexauth.DynamicAgentClientID || q.Get("agent_name_hint") != "Voxt" {
		t.Fatalf("unexpected initial SIWC params: %+v", q)
	}
	if q.Get("ext_agent_host_id") != hostID || q.Get("resource") != codexauth.SIWCResource {
		t.Fatalf("missing host/resource params: %+v", q)
	}
	if !strings.Contains(q.Get("scope"), "chatgpt.tokens.use.direct") {
		t.Fatalf("missing direct token scope: %q", q.Get("scope"))
	}
	if q.Get("originator") != "" {
		t.Fatalf("must not send codex_cli_rs originator: %q", q.Get("originator"))
	}

	// Re-auth with existing issued client_id must reuse it and omit agent_name_hint.
	res2, err := codexAuthStart(CodexAuthStartRequest{
		HostID:           hostID,
		ExistingClientID: "oaiapp_existing_42",
	}, nil)
	if err != nil {
		t.Fatalf("codexAuthStart reauth: %v", err)
	}
	defer codexAuthCancel(CodexAuthCancelRequest{SessionID: res2.SessionID})

	u2, _ := url.Parse(res2.AuthorizeURL)
	q2 := u2.Query()
	if q2.Get("client_id") != "oaiapp_existing_42" || q2.Get("agent_name_hint") != "" {
		t.Fatalf("unexpected reauth params: %+v", q2)
	}
}

func TestCodexAuthSIWCWaitAndExchange(t *testing.T) {
	idPayload, _ := json.Marshal(map[string]any{
		"email": "siwc@example.com",
		"https://api.openai.com/auth": map[string]any{
			"chatgpt_account_id": "acct_siwc_1",
		},
	})
	fakeJWT := "eyJhbGciOiJub25lIn0." + base64.RawURLEncoding.EncodeToString(idPayload) + ".sig"

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/accounts/oauth/token" {
			http.NotFound(w, r)
			return
		}
		_ = r.ParseForm()
		if r.PostForm.Get("client_id") != "oaiapp_issued_77" {
			http.Error(w, `{"error":"invalid_client"}`, http.StatusBadRequest)
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id_token":      fakeJWT,
			"access_token":  fakeJWT,
			"refresh_token": "rt-siwc-fake-1",
			"expires_in":    3600,
		})
	}))
	defer srv.Close()

	orig := codexEndpointsOverride
	codexEndpointsOverride = &codexauth.Endpoints{
		Authorize: srv.URL + "/api/accounts/authorize",
		Token:     srv.URL + "/api/accounts/oauth/token",
	}
	defer func() { codexEndpointsOverride = orig }()

	hostID := "urn:uuid:22222222-3333-4444-8555-666666666666"
	started, err := codexAuthStart(CodexAuthStartRequest{HostID: hostID}, srv.Client())
	if err != nil {
		t.Fatalf("start: %v", err)
	}
	defer codexAuthCancel(CodexAuthCancelRequest{SessionID: started.SessionID})

	// Simulate loopback callback carrying dynamically issued client_id.
	go func() {
		resp, err := http.Get(started.RedirectURI + "?code=siwc-code-1&state=" + url.QueryEscape(started.State) + "&client_id=oaiapp_issued_77")
		if err == nil {
			resp.Body.Close()
		}
	}()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	got, err := codexAuthWait(ctx, CodexAuthWaitRequest{SessionID: started.SessionID}, srv.Client())
	if err != nil {
		t.Fatalf("codexAuthWait: %v", err)
	}
	if !codexauth.IsSIWC(got.Item) || got.Mode != codexauth.ModeSIWC || got.ClientID != "oaiapp_issued_77" || got.HostID != hostID {
		t.Fatalf("unexpected wait result: %+v", got)
	}

	status := codexAuthStatus(CodexAuthStatusRequest{Item: got.Item})
	if !status.SignedIn || status.Mode != codexauth.ModeSIWC || status.ClientID != "oaiapp_issued_77" || status.HostID != hostID {
		t.Fatalf("unexpected status: %+v", status)
	}

	// Manual exchange with callback URL carrying client_id.
	ex, err := codexAuthExchange(context.Background(), CodexAuthExchangeRequest{
		Input:       started.RedirectURI + "?code=siwc-code-2&state=" + url.QueryEscape(started.State) + "&client_id=oaiapp_issued_77",
		RedirectURI: started.RedirectURI,
		State:       started.State,
		Verifier:    started.Verifier,
		HostID:      hostID,
		Mode:        codexauth.ModeSIWC,
	}, srv.Client())
	if err != nil {
		t.Fatalf("codexAuthExchange: %v", err)
	}
	if ex.ClientID != "oaiapp_issued_77" || ex.Mode != codexauth.ModeSIWC {
		t.Fatalf("unexpected manual exchange result: %+v", ex)
	}
}

func TestProviderAuthOpenRouterWaitAndExchange(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/api/v1/auth/keys" {
			http.NotFound(w, r)
			return
		}
		var body map[string]string
		_ = json.NewDecoder(r.Body).Decode(&body)
		if body["code"] == "" || body["code_verifier"] == "" {
			http.Error(w, `{"error":"missing"}`, http.StatusBadRequest)
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"key":     "sk-or-v1-fake-001",
			"user_id": "user_or_99",
		})
	}))
	defer srv.Close()

	orig := openRouterEndpointsOverride
	openRouterEndpointsOverride = &providerauth.OpenRouterEndpoints{
		Authorize: srv.URL + "/auth",
		Keys:      srv.URL + "/api/v1/auth/keys",
	}
	defer func() { openRouterEndpointsOverride = orig }()

	var calls Calls
	calls.HTTP = srv.Client()

	startParams, _ := json.Marshal(ProviderAuthStartRequest{Provider: "openrouter"})
	startRes, startErr := decodeReply[ProviderAuthStartResult](t, calls.Call("or-1", MethodProviderAuthStart, startParams))
	if startErr != nil {
		t.Fatalf("provider start error: %+v", startErr)
	}
	if !strings.HasPrefix(startRes.AuthorizeURL, srv.URL+"/auth?") {
		t.Fatalf("unexpected authorizeURL: %q", startRes.AuthorizeURL)
	}
	if !strings.Contains(startRes.RedirectURI, "/auth/callback/"+startRes.State) {
		t.Fatalf("expected path state in redirectURI: %q", startRes.RedirectURI)
	}

	go func() {
		resp, err := http.Get(startRes.RedirectURI + "?code=or-cb-code-1")
		if err == nil {
			resp.Body.Close()
		}
	}()

	waitParams, _ := json.Marshal(ProviderAuthWaitRequest{SessionID: startRes.SessionID})
	waitRes, waitErr := decodeReply[ProviderAuthResult](t, calls.Call("or-2", MethodProviderAuthWait, waitParams))
	if waitErr != nil {
		t.Fatalf("provider wait error: %+v", waitErr)
	}
	if waitRes.Provider != "openrouter" || waitRes.CredentialKind != providerauth.CredentialKindAPIKey || waitRes.Secret != "sk-or-v1-fake-001" || waitRes.UserID != "user_or_99" {
		t.Fatalf("unexpected wait result: %+v", waitRes)
	}

	// Manual exchange path with full URL.
	startRes2, startErr2 := decodeReply[ProviderAuthStartResult](t, calls.Call("or-3", MethodProviderAuthStart, startParams))
	if startErr2 != nil {
		t.Fatalf("second start error: %+v", startErr2)
	}
	exParams, _ := json.Marshal(ProviderAuthExchangeRequest{
		SessionID: startRes2.SessionID,
		Provider:  "openrouter",
		Input:     startRes2.RedirectURI + "?code=or-manual-code-2",
	})
	exRes, exErr := decodeReply[ProviderAuthResult](t, calls.Call("or-4", MethodProviderAuthExchange, exParams))
	if exErr != nil {
		t.Fatalf("provider exchange error: %+v", exErr)
	}
	if exRes.Secret != "sk-or-v1-fake-001" {
		t.Fatalf("unexpected exchange result: %+v", exRes)
	}
}

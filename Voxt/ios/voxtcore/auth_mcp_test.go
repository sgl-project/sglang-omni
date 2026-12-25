package voxtcore

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/codexauth"
)

func TestPresetsIncludesCodexSignIn(t *testing.T) {
	var found bool
	for _, p := range Presets() {
		if p.ID == "codex" {
			found = true
			if !p.SignIn {
				t.Fatalf("expected codex preset to have SignIn=true")
			}
		}
	}
	if !found {
		t.Fatalf("expected Presets() to include codex")
	}
}

func TestCodexAuthExchangeAndStatus(t *testing.T) {
	idPayload, _ := json.Marshal(map[string]any{
		"email": "alex@example.com",
		"https://api.openai.com/auth": map[string]any{
			"chatgpt_account_id": "acct_42",
		},
	})
	fakeJWT := "eyJhbGciOiJub25lIn0." + base64.RawURLEncoding.EncodeToString(idPayload) + ".sig"

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/oauth/token" {
			http.NotFound(w, r)
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id_token":      fakeJWT,
			"access_token":  fakeJWT,
			"refresh_token": "rt_test_999",
			"expires_in":    3600,
		})
	}))
	defer srv.Close()

	orig := codexEndpointsOverride
	codexEndpointsOverride = &codexauth.Endpoints{Authorize: srv.URL + "/oauth/authorize", Token: srv.URL + "/oauth/token"}
	defer func() { codexEndpointsOverride = orig }()

	res, err := codexAuthExchange(context.Background(), CodexAuthExchangeRequest{
		Input:       "http://localhost:1455/auth/callback?code=code_123&state=st_abc&client_id=oaiapp_test_42",
		RedirectURI: "http://localhost:1455/auth/callback",
		State:       "st_abc",
		Verifier:    "verifier_xyz",
	}, srv.Client())
	if err != nil {
		t.Fatalf("codexAuthExchange failed: %v", err)
	}
	if res.Email != "alex@example.com" || res.Item == "" || res.Mode != codexauth.ModeSIWC || res.ClientID != "oaiapp_test_42" {
		t.Fatalf("unexpected exchange result: %+v", res)
	}
	status := codexAuthStatus(CodexAuthStatusRequest{Item: res.Item})
	if !status.SignedIn || status.Email != "alex@example.com" || status.Mode != codexauth.ModeSIWC || status.ClientID != "oaiapp_test_42" {
		t.Fatalf("unexpected status: %+v", status)
	}
	// Legacy non-SIWC item must report signed out.
	legacyRaw, _ := json.Marshal(map[string]string{"r": "rt_old", "a": "acct_old", "e": "old@example.com"})
	legacyStatus := codexAuthStatus(CodexAuthStatusRequest{Item: base64.RawURLEncoding.EncodeToString(legacyRaw)})
	if legacyStatus.SignedIn {
		t.Fatalf("expected legacy non-SIWC item to report SignedIn=false, got %+v", legacyStatus)
	}
}

func TestMCPOAuthDiscoveryPathInsertionAndToolsCall(t *testing.T) {
	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/mcp":
			auth := r.Header.Get("Authorization")
			if auth != "Bearer tok_valid" {
				w.Header().Set("WWW-Authenticate", `Bearer realm="mcp", resource_metadata="`+srv.URL+`/.well-known/oauth-protected-resource/mcp", scope="mcp-tool:docs:create-doc offline_access"`)
				w.WriteHeader(http.StatusUnauthorized)
				_, _ = w.Write([]byte(`{"error":{"code":-32010,"message":"oauth required"}}`))
				return
			}
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			switch body["method"] {
			case "initialize":
				w.Header().Set("Mcp-Session-Id", "sid-1")
				_ = json.NewEncoder(w).Encode(map[string]any{
					"jsonrpc": "2.0", "id": 1,
					"result": map[string]any{"serverInfo": map[string]any{"name": "Feishu MCP"}},
				})
			case "notifications/initialized":
				w.WriteHeader(http.StatusAccepted)
			case "tools/list":
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = w.Write([]byte("event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{\"tools\":[{\"name\":\"create-doc\",\"description\":\"Create doc\"}]}}\n\n"))
			case "tools/call":
				_ = json.NewEncoder(w).Encode(map[string]any{
					"jsonrpc": "2.0", "id": 2,
					"result": map[string]any{
						"content": []map[string]any{{"type": "text", "text": `{"doc_url":"https://acme.feishu.cn/docx/doxcn123"}`}},
					},
				})
			}
		case "/.well-known/oauth-protected-resource/mcp":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"resource":              srv.URL + "/mcp",
				"authorization_servers": []string{srv.URL + "/mcp-auth"},
			})
		case "/.well-known/oauth-authorization-server/mcp-auth":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"issuer":                 srv.URL + "/mcp-auth",
				"authorization_endpoint": srv.URL + "/oauth/authorize",
				"token_endpoint":         srv.URL + "/oauth/token",
				"registration_endpoint":  srv.URL + "/dcr",
			})
		case "/dcr":
			w.WriteHeader(http.StatusCreated)
			_ = json.NewEncoder(w).Encode(map[string]any{"client_id": "cli_feishu_test"})
		case "/oauth/token":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"access_token":  "tok_valid",
				"refresh_token": "rt_feishu",
				"expires_in":    3600,
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	started, err := mcpOAuthStart(context.Background(), MCPOAuthStartRequest{Endpoint: srv.URL + "/mcp"}, srv.Client())
	if err != nil {
		t.Fatalf("mcpOAuthStart failed: %v", err)
	}
	defer mcpOAuthCancel(MCPOAuthCancelRequest{SessionID: started.SessionID})
	if started.ClientID != "cli_feishu_test" || !strings.Contains(started.AuthorizeURL, "code_challenge_method=S256") {
		t.Fatalf("unexpected oauth start: %+v", started)
	}

	tok, err := mcpOAuthExchange(context.Background(), MCPOAuthExchangeRequest{
		SessionID: started.SessionID,
		Input:     started.RedirectURI + "?code=c_123&state=" + started.State,
	}, srv.Client())
	if err != nil || tok.AccessToken != "tok_valid" {
		t.Fatalf("mcpOAuthExchange failed: tok=%+v err=%v", tok, err)
	}

	// Unauthorized check returns Unauthorized=true cleanly
	unauth, err := mcpToolsList(context.Background(), MCPToolsListRequest{Endpoint: srv.URL + "/mcp"}, srv.Client())
	if err != nil || !unauth.Unauthorized {
		t.Fatalf("expected Unauthorized=true, got %+v err=%v", unauth, err)
	}

	// Authorized tools/list over SSE
	listed, err := mcpToolsList(context.Background(), MCPToolsListRequest{
		Endpoint: srv.URL + "/mcp",
		Headers:  map[string]string{"Authorization": "Bearer " + tok.AccessToken},
	}, srv.Client())
	if err != nil || listed.ServerName != "Feishu MCP" || len(listed.Tools) != 1 || listed.Tools[0].Name != "create-doc" {
		t.Fatalf("unexpected tools list: %+v err=%v", listed, err)
	}

	// Authorized tools/call
	called, err := mcpToolsCall(context.Background(), MCPToolsCallRequest{
		Endpoint:      srv.URL + "/mcp",
		Headers:       map[string]string{"Authorization": "Bearer " + tok.AccessToken},
		ToolName:      "create-doc",
		ArgumentsJSON: `{"title":"Weekly","markdown":"Notes"}`,
	}, srv.Client())
	if err != nil || called.IsError || !strings.Contains(called.ResultJSON, "https://acme.feishu.cn/docx/doxcn123") {
		t.Fatalf("unexpected tools call: %+v err=%v", called, err)
	}
}

func TestMCPUnauthorized401OnlyAndSessionPoolingRetry(t *testing.T) {
	var initCount int
	var activeSID = "sid-a"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/forbidden" {
			w.WriteHeader(http.StatusForbidden)
			_, _ = w.Write([]byte(`{"error":"insufficient_scope"}`))
			return
		}
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		switch body["method"] {
		case "initialize":
			initCount++
			if initCount > 1 {
				activeSID = "sid-b"
			}
			w.Header().Set("Mcp-Session-Id", activeSID)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"jsonrpc": "2.0", "id": 1,
				"result": map[string]any{"serverInfo": map[string]any{"name": "Pool MCP"}},
			})
		case "notifications/initialized":
			w.WriteHeader(http.StatusAccepted)
		case "tools/list":
			if r.Header.Get("Mcp-Session-Id") != activeSID {
				w.WriteHeader(http.StatusNotFound)
				_, _ = w.Write([]byte(`{"error":"session expired"}`))
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"jsonrpc": "2.0", "id": 2,
				"result": map[string]any{"tools": []map[string]any{{"name": "ping"}}},
			})
		case "tools/call":
			if r.Header.Get("Mcp-Session-Id") != activeSID {
				w.WriteHeader(http.StatusNotFound)
				_, _ = w.Write([]byte(`{"error":"session expired"}`))
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"jsonrpc": "2.0", "id": 2,
				"result": map[string]any{"content": []map[string]any{{"type": "text", "text": "pong"}}},
			})
		}
	}))
	defer srv.Close()

	// HTTP 403 must NOT set Unauthorized=true (only 401 means expired token).
	res403, err := mcpToolsList(context.Background(), MCPToolsListRequest{Endpoint: srv.URL + "/forbidden"}, srv.Client())
	if err == nil || res403.Unauthorized {
		t.Fatalf("expected 403 to return error with Unauthorized=false, got res=%+v err=%v", res403, err)
	}

	// Session pooling: tools/list + tools/call share one initialize handshake.
	listed, err := mcpToolsList(context.Background(), MCPToolsListRequest{
		Endpoint: srv.URL + "/mcp",
		Headers:  map[string]string{"Authorization": "Bearer pool_tok"},
	}, srv.Client())
	if err != nil || len(listed.Tools) != 1 || initCount != 1 {
		t.Fatalf("expected 1 init after tools/list, got initCount=%d err=%v listed=%+v", initCount, err, listed)
	}
	called, err := mcpToolsCall(context.Background(), MCPToolsCallRequest{
		Endpoint: srv.URL + "/mcp",
		Headers:  map[string]string{"Authorization": "Bearer pool_tok"},
		ToolName: "ping",
	}, srv.Client())
	if err != nil || initCount != 1 || !strings.Contains(called.ResultJSON, "pong") {
		t.Fatalf("expected pooled session reuse (initCount=1), got initCount=%d err=%v called=%+v", initCount, err, called)
	}

	// Simulate server session expiry: must evict, re-handshake once, and succeed.
	activeSID = "sid-expired-switch"
	called2, err := mcpToolsCall(context.Background(), MCPToolsCallRequest{
		Endpoint: srv.URL + "/mcp",
		Headers:  map[string]string{"Authorization": "Bearer pool_tok"},
		ToolName: "ping",
	}, srv.Client())
	if err != nil || initCount != 2 || !strings.Contains(called2.ResultJSON, "pong") {
		t.Fatalf("expected transparent re-handshake (initCount=2), got initCount=%d err=%v called=%+v", initCount, err, called2)
	}
}

func TestMCPOAuthReconnectReRegistersWithDCR(t *testing.T) {
	var regCount int
	var lastRedirect string
	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/.well-known/oauth-protected-resource/mcp":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"resource":              srv.URL + "/mcp",
				"authorization_servers": []string{srv.URL},
			})
		case "/.well-known/oauth-authorization-server":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"issuer":                 srv.URL,
				"authorization_endpoint": srv.URL + "/auth",
				"token_endpoint":         srv.URL + "/token",
				"registration_endpoint":  srv.URL + "/dcr",
			})
		case "/dcr":
			regCount++
			var req struct {
				RedirectURIs []string `json:"redirect_uris"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			if len(req.RedirectURIs) > 0 {
				lastRedirect = req.RedirectURIs[0]
			}
			w.WriteHeader(http.StatusCreated)
			_ = json.NewEncoder(w).Encode(map[string]any{"client_id": "cli_new", "client_secret": "sec_new"})
		default:
			w.WriteHeader(http.StatusUnauthorized)
		}
	}))
	defer srv.Close()

	started, err := mcpOAuthStart(context.Background(), MCPOAuthStartRequest{
		Endpoint: srv.URL + "/mcp",
		ClientID: "cli_stale",
	}, srv.Client())
	if err != nil {
		t.Fatalf("mcpOAuthStart reconnect failed: %v", err)
	}
	defer mcpOAuthCancel(MCPOAuthCancelRequest{SessionID: started.SessionID})
	if regCount != 1 || started.ClientID != "cli_new" || started.ClientSecret != "sec_new" || lastRedirect != started.RedirectURI {
		t.Fatalf("expected fresh DCR registration matching loopback URI, got regCount=%d started=%+v lastRedirect=%s", regCount, started, lastRedirect)
	}
}

func TestOAuthDiscoveryViaOpenAIModelsEndpoint(t *testing.T) {
	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1":
			w.WriteHeader(http.StatusMethodNotAllowed)
		case "/v1/models":
			w.Header().Set("WWW-Authenticate", `Bearer resource_metadata="`+srv.URL+`/.well-known/oauth-protected-resource/v1", scope="models:read inference"`)
			w.WriteHeader(http.StatusUnauthorized)
		case "/.well-known/oauth-protected-resource/v1":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"resource":              srv.URL + "/v1",
				"authorization_servers": []string{srv.URL},
			})
		case "/.well-known/oauth-authorization-server":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"issuer":                 srv.URL,
				"authorization_endpoint": srv.URL + "/auth",
				"token_endpoint":         srv.URL + "/token",
				"registration_endpoint":  srv.URL + "/dcr",
			})
		case "/dcr":
			w.WriteHeader(http.StatusCreated)
			_ = json.NewEncoder(w).Encode(map[string]any{"client_id": "cli_ai"})
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	started, err := mcpOAuthStart(context.Background(), MCPOAuthStartRequest{
		Endpoint:   srv.URL + "/v1",
		ClientName: "Voxt iOS",
	}, srv.Client())
	if err != nil {
		t.Fatalf("expected OAuth discovery via /v1/models to succeed, got: %v", err)
	}
	defer mcpOAuthCancel(MCPOAuthCancelRequest{SessionID: started.SessionID})
	if started.TokenEndpoint != srv.URL+"/token" {
		t.Fatalf("unexpected token endpoint: %s", started.TokenEndpoint)
	}
	if !strings.Contains(started.AuthorizeURL, "scope=models%3Aread+inference") {
		t.Fatalf("expected scope from /v1/models WWW-Authenticate header in authorizeURL, got: %s", started.AuthorizeURL)
	}
}

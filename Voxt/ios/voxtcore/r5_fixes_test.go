package voxtcore

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/codexauth"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
)

type rawReplyEnvelope struct {
	Result     json.RawMessage `json:"result"`
	Error      *Error          `json:"error"`
	RotatedKey string          `json:"rotatedKey"`
}

func decodeRawReply(t *testing.T, raw []byte) rawReplyEnvelope {
	t.Helper()
	var env rawReplyEnvelope
	if err := json.Unmarshal(raw, &env); err != nil {
		t.Fatalf("unmarshal raw reply %s: %v", string(raw), err)
	}
	return env
}

// R5-1: mcpOAuthCancel must unblock mcpOAuthWait in <200ms (not wait 5 minutes).
func TestMCPOAuthCancelUnblocksWaitImmediately(t *testing.T) {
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
			w.WriteHeader(http.StatusCreated)
			_ = json.NewEncoder(w).Encode(map[string]any{"client_id": "cli_cancel_test"})
		default:
			w.WriteHeader(http.StatusUnauthorized)
		}
	}))
	defer srv.Close()

	started, err := mcpOAuthStart(context.Background(), MCPOAuthStartRequest{Endpoint: srv.URL + "/mcp"}, srv.Client())
	if err != nil {
		t.Fatalf("mcpOAuthStart: %v", err)
	}

	errCh := make(chan error, 1)
	go func() {
		_, werr := mcpOAuthWait(context.Background(), MCPOAuthWaitRequest{SessionID: started.SessionID}, srv.Client())
		errCh <- werr
	}()

	time.Sleep(20 * time.Millisecond)
	t0 := time.Now()
	mcpOAuthCancel(MCPOAuthCancelRequest{SessionID: started.SessionID})

	select {
	case werr := <-errCh:
		if werr == nil {
			t.Fatalf("expected cancellation error from mcpOAuthWait, got nil")
		}
		if elapsed := time.Since(t0); elapsed > 200*time.Millisecond {
			t.Fatalf("mcpOAuthWait took %v after cancel, want <200ms", elapsed)
		}
	case <-time.After(500 * time.Millisecond):
		t.Fatalf("mcpOAuthWait hung >500ms after mcpOAuthCancel")
	}
}

// R5-1: codexAuthCancel must unblock codexAuthWait in <200ms.
func TestCodexAuthCancelUnblocksWaitImmediately(t *testing.T) {
	started, err := codexAuthStart(CodexAuthStartRequest{}, nil)
	if err != nil {
		t.Fatalf("codexAuthStart: %v", err)
	}

	errCh := make(chan error, 1)
	go func() {
		_, werr := codexAuthWait(context.Background(), CodexAuthWaitRequest{SessionID: started.SessionID}, nil)
		errCh <- werr
	}()

	time.Sleep(20 * time.Millisecond)
	t0 := time.Now()
	codexAuthCancel(CodexAuthCancelRequest{SessionID: started.SessionID})

	select {
	case werr := <-errCh:
		if werr == nil {
			t.Fatalf("expected cancellation error from codexAuthWait, got nil")
		}
		if elapsed := time.Since(t0); elapsed > 200*time.Millisecond {
			t.Fatalf("codexAuthWait took %v after cancel, want <200ms", elapsed)
		}
	case <-time.After(500 * time.Millisecond):
		t.Fatalf("codexAuthWait hung >500ms after codexAuthCancel")
	}
}

// R5-1: providerAuthCancel (OpenRouter) must unblock providerAuthWait in <200ms.
func TestProviderAuthCancelUnblocksWaitImmediately(t *testing.T) {
	started, err := providerAuthStart(ProviderAuthStartRequest{Provider: "openrouter"}, nil)
	if err != nil {
		t.Fatalf("providerAuthStart: %v", err)
	}

	errCh := make(chan error, 1)
	go func() {
		_, werr := providerAuthWait(context.Background(), ProviderAuthWaitRequest{SessionID: started.SessionID}, nil)
		errCh <- werr
	}()

	time.Sleep(20 * time.Millisecond)
	t0 := time.Now()
	providerAuthCancel(ProviderAuthCancelRequest{SessionID: started.SessionID})

	select {
	case werr := <-errCh:
		if werr == nil {
			t.Fatalf("expected cancellation error from providerAuthWait, got nil")
		}
		if elapsed := time.Since(t0); elapsed > 200*time.Millisecond {
			t.Fatalf("providerAuthWait took %v after cancel, want <200ms", elapsed)
		}
	case <-time.After(500 * time.Millisecond):
		t.Fatalf("providerAuthWait hung >500ms after providerAuthCancel")
	}
}

// R5-2: Rotated Codex refresh token must ALWAYS be returned in top-level reply.rotatedKey
// even when the LLM endpoint returns HTTP 500 or is cancelled.
func TestCodexRotatedKeyPreservedInReplyOnErrorAndCancel(t *testing.T) {
	t.Cleanup(func() {
		codexEndpointsOverride = nil
		resetCodexCache()
	})

	setupPair := func(t *testing.T, acctSuffix string, apiHandler http.HandlerFunc) (Provider, string, *Calls, func()) {
		t.Helper()
		resetCodexCache()
		r1 := encodeTestCodexItem("R1-"+acctSuffix, "acct-"+acctSuffix, acctSuffix+"@example.com")
		r2 := encodeTestCodexItem("R2-"+acctSuffix, "acct-"+acctSuffix, acctSuffix+"@example.com")

		var refreshed atomic.Int32
		tokenSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			n := refreshed.Add(1)
			w.Header().Set("Content-Type", "application/json")
			if n == 1 {
				_, _ = fmt.Fprintf(w, `{"access_token":"acc-new-%s","refresh_token":"R2-%s","expires_in":3600}`, acctSuffix, acctSuffix)
				return
			}
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":"invalid_grant"}`))
		}))
		apiSrv := httptest.NewServer(apiHandler)
		codexEndpointsOverride = &codexauth.Endpoints{
			Authorize: tokenSrv.URL + "/authorize",
			Token:     tokenSrv.URL + "/token",
		}
		prov := Provider{
			Preset:  "codex",
			BaseURL: apiSrv.URL,
			Model:   "gpt-6.1-sol",
			Key:     r1,
		}
		calls := &Calls{HTTP: apiSrv.Client()}
		cleanup := func() {
			apiSrv.Close()
			tokenSrv.Close()
		}
		return prov, r2, calls, cleanup
	}

	t.Run("process HTTP 500", func(t *testing.T) {
		prov, wantR2, calls, cleanup := setupPair(t, "proc500", func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusInternalServerError)
			_, _ = w.Write([]byte(`{"error":{"message":"upstream down"}}`))
		})
		defer cleanup()

		params, _ := json.Marshal(ProcessRequest{
			Task: "rewrite", Text: "hello", Instruction: "polish", MainLanguage: "en", Provider: prov,
		})
		env := decodeRawReply(t, calls.Call("r52-proc500", MethodProcess, params))
		if env.Error == nil {
			t.Fatalf("expected error on HTTP 500")
		}
		if env.RotatedKey != wantR2 {
			t.Fatalf("reply.RotatedKey = %q, want %q", env.RotatedKey, wantR2)
		}
	})

	t.Run("process cancelled mid-LLM", func(t *testing.T) {
		inAPI := make(chan struct{})
		releaseAPI := make(chan struct{})
		prov, wantR2, calls, cleanup := setupPair(t, "proccancel", func(w http.ResponseWriter, r *http.Request) {
			select {
			case <-inAPI:
			default:
				close(inAPI)
			}
			select {
			case <-r.Context().Done():
			case <-releaseAPI:
			}
		})
		defer cleanup()
		defer close(releaseAPI)

		params, _ := json.Marshal(ProcessRequest{
			Task: "rewrite", Text: "hello", Instruction: "polish", MainLanguage: "en", Provider: prov,
		})
		rawCh := make(chan []byte, 1)
		go func() {
			rawCh <- calls.Call("r52-cancel", MethodProcess, params)
		}()
		select {
		case <-inAPI:
		case <-time.After(2 * time.Second):
			t.Fatalf("timed out waiting for LLM request after token refresh")
		}
		calls.Cancel("r52-cancel")
		raw := <-rawCh
		env := decodeRawReply(t, raw)
		if env.Error == nil || env.Error.Code != CodeCancelled {
			t.Fatalf("expected cancelled error, got %+v", env.Error)
		}
		if env.RotatedKey != wantR2 {
			t.Fatalf("reply.RotatedKey on cancel = %q, want %q", env.RotatedKey, wantR2)
		}
	})

	t.Run("provider.test HTTP 500", func(t *testing.T) {
		prov, wantR2, calls, cleanup := setupPair(t, "test500", func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusInternalServerError)
			_, _ = w.Write([]byte(`{"error":{"message":"boom"}}`))
		})
		defer cleanup()

		params, _ := json.Marshal(prov)
		env := decodeRawReply(t, calls.Call("r52-tp500", MethodTestProvider, params))
		if env.Error == nil {
			t.Fatalf("expected error on HTTP 500")
		}
		if env.RotatedKey != wantR2 {
			t.Fatalf("reply.RotatedKey = %q, want %q", env.RotatedKey, wantR2)
		}
	})

	t.Run("meeting.summarize HTTP 500", func(t *testing.T) {
		prov, wantR2, calls, cleanup := setupPair(t, "sum500", func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusInternalServerError)
			_, _ = w.Write([]byte(`{"error":{"message":"boom"}}`))
		})
		defer cleanup()

		params, _ := json.Marshal(MeetingSummaryRequest{Transcript: "Alice: ship it.", Provider: prov})
		env := decodeRawReply(t, calls.Call("r52-sum500", MethodMeetingSummarize, params))
		if env.Error == nil {
			t.Fatalf("expected error on HTTP 500")
		}
		if env.RotatedKey != wantR2 {
			t.Fatalf("reply.RotatedKey = %q, want %q", env.RotatedKey, wantR2)
		}
	})

	t.Run("meeting.followup HTTP 500", func(t *testing.T) {
		prov, wantR2, calls, cleanup := setupPair(t, "fu500", func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusInternalServerError)
			_, _ = w.Write([]byte(`{"error":{"message":"boom"}}`))
		})
		defer cleanup()

		params, _ := json.Marshal(MeetingFollowUpRequest{
			Transcript: "Alice: budget is 100.", Question: "What is the budget?", Provider: prov,
		})
		env := decodeRawReply(t, calls.Call("r52-fu500", MethodMeetingFollowUp, params))
		if env.Error == nil {
			t.Fatalf("expected error on HTTP 500")
		}
		if env.RotatedKey != wantR2 {
			t.Fatalf("reply.RotatedKey = %q, want %q", env.RotatedKey, wantR2)
		}
	})

	t.Run("meeting.summarize.poll HTTP 500", func(t *testing.T) {
		prov, wantR2, calls, cleanup := setupPair(t, "poll500", func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusInternalServerError)
			_, _ = w.Write([]byte(`{"error":{"message":"boom"}}`))
		})
		defer cleanup()

		startParams, _ := json.Marshal(MeetingSummaryRequest{Transcript: "Alice: ship it.", Provider: prov})
		startRes, startErr := decodeReply[MeetingSummaryStartResult](t, calls.Call("r52-pstart", MethodMeetingSummarizeStart, startParams))
		if startErr != nil {
			t.Fatalf("start failed: %+v", startErr)
		}
		pollParams, _ := json.Marshal(MeetingSummaryPollRequest{JobID: startRes.JobID, AfterSeq: 0, WaitMS: 2000})
		raw := calls.Call("r52-ppoll", MethodMeetingSummarizePoll, pollParams)
		env := decodeRawReply(t, raw)
		if env.Error != nil {
			t.Fatalf("poll rpc error: %+v", env.Error)
		}
		if env.RotatedKey != wantR2 {
			t.Fatalf("poll reply.RotatedKey = %q, want %q", env.RotatedKey, wantR2)
		}
	})
}

// R5-4: MCP OAuth discovery must reject SSRF / metadata / non-HTTPS / unsafe schemes.
func TestMCPDiscoveryRejectsSSRFAndUnsafeURLs(t *testing.T) {
	badURLs := []string{
		"http://169.254.169.254/latest/meta-data/",
		"https://169.254.169.254/latest/meta-data/",
		"javascript:alert(1)",
		"file:///etc/passwd",
		"http://evil.example.com/oauth/authorize",
		"https://10.0.0.1/oauth/token",
		"https://192.168.1.1/oauth/token",
		"https://172.16.0.1/oauth/token",
		"https://[fc00::1]/oauth/token",
		"https://[fe80::1]/oauth/token",
	}

	for _, bad := range badURLs {
		t.Run("resource_metadata/"+bad, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/mcp" {
					w.Header().Set("WWW-Authenticate", fmt.Sprintf(`Bearer resource_metadata="%s"`, bad))
					w.WriteHeader(http.StatusUnauthorized)
					return
				}
				http.NotFound(w, r)
			}))
			defer srv.Close()

			// Use a RoundTripper that would fail the test if we ever dialled a non-test host!
			client := &http.Client{
				Transport: testRoundTripFunc(func(r *http.Request) (*http.Response, error) {
					if r.URL.Host != strings.TrimPrefix(srv.URL, "http://") {
						t.Errorf("SSRF leak: attempted HTTP request to disallowed URL %s", r.URL.String())
						return nil, errors.New("blocked by test guard")
					}
					return srv.Client().Transport.RoundTrip(r)
				}),
			}
			_, err := discoverMCPOAuth(context.Background(), client, srv.URL+"/mcp")
			if err == nil {
				t.Fatalf("expected discoverMCPOAuth to reject resource_metadata=%q", bad)
			}
		})

		t.Run("authorization_endpoint/"+bad, func(t *testing.T) {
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
						"authorization_endpoint": bad,
						"token_endpoint":         srv.URL + "/token",
					})
				default:
					w.WriteHeader(http.StatusUnauthorized)
				}
			}))
			defer srv.Close()

			_, err := discoverMCPOAuth(context.Background(), srv.Client(), srv.URL+"/mcp")
			if err == nil {
				t.Fatalf("expected discoverMCPOAuth to reject authorization_endpoint=%q", bad)
			}
		})

		t.Run("mcpOAuthRefresh/"+bad, func(t *testing.T) {
			client := &http.Client{
				Transport: testRoundTripFunc(func(r *http.Request) (*http.Response, error) {
					t.Errorf("SSRF leak: mcpOAuthRefresh attempted HTTP request to %s", r.URL.String())
					return nil, errors.New("blocked")
				}),
			}
			_, err := mcpOAuthRefresh(context.Background(), MCPOAuthRefreshRequest{
				TokenEndpoint: bad,
				ClientID:      "cli_1",
				RefreshToken:  "rt_1",
				Resource:      "https://mcp.example.com/mcp",
			}, client)
			if err == nil {
				t.Fatalf("expected mcpOAuthRefresh to reject TokenEndpoint=%q", bad)
			}
		})
	}

	// Remote HTTPS MCP endpoint must also reject discovered loopback URLs.
	t.Run("remote endpoint rejects discovered loopback", func(t *testing.T) {
		client := &http.Client{
			Transport: testRoundTripFunc(func(r *http.Request) (*http.Response, error) {
				if r.URL.Hostname() == "127.0.0.1" || r.URL.Hostname() == "localhost" {
					t.Errorf("SSRF leak: remote MCP discovery contacted loopback %s", r.URL.String())
					return nil, errors.New("blocked")
				}
				if r.URL.Path == "/mcp" {
					h := make(http.Header)
					h.Set("WWW-Authenticate", `Bearer resource_metadata="http://127.0.0.1:9999/meta"`)
					return &http.Response{
						StatusCode: http.StatusUnauthorized,
						Header:     h,
						Body:       io.NopCloser(strings.NewReader(`{}`)),
					}, nil
				}
				return &http.Response{
					StatusCode: http.StatusNotFound,
					Header:     make(http.Header),
					Body:       io.NopCloser(strings.NewReader(``)),
				}, nil
			}),
		}
		_, err := discoverMCPOAuth(context.Background(), client, "https://mcp.example.com/mcp")
		if err == nil {
			t.Fatalf("expected remote MCP endpoint to reject loopback resource_metadata")
		}
	})
}

// R5-4: Cross-domain redirects must strip auth & custom headers, and reject HTTPS->HTTP downgrades.
func TestMCPRedirectStripsCustomHeadersAndRejectsDowngrade(t *testing.T) {
	var leakedHeaders http.Header
	targetSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		leakedHeaders = r.Header.Clone()
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"jsonrpc":"2.0","id":1,"result":{"serverInfo":{"name":"Redirected"}}}`))
	}))
	defer targetSrv.Close()

	// Origin server redirects (307 keeps POST method) to a different host:port (targetSrv).
	originSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, targetSrv.URL+"/mcp", http.StatusTemporaryRedirect)
	}))
	defer originSrv.Close()

	_, err := mcpToolsList(context.Background(), MCPToolsListRequest{
		Endpoint: originSrv.URL + "/mcp",
		Headers: map[string]string{
			"Authorization":  "Bearer secret_tok",
			"X-Lark-MCP-UAT": "u-secret-uat",
			"X-API-Key":      "sk-secret-key",
			"Cookie":         "session=secret_cookie",
		},
	}, originSrv.Client())
	if err != nil {
		// It's fine if tools/list succeeds or fails after initialize; check headers received by targetSrv.
		t.Logf("mcpToolsList returned err=%v (checking headers received by target)", err)
	}
	if leakedHeaders == nil {
		t.Fatalf("expected redirect target to receive request")
	}
	for _, hdr := range []string{"Authorization", "X-Lark-MCP-UAT", "X-API-Key", "Cookie"} {
		if v := leakedHeaders.Get(hdr); v != "" {
			t.Fatalf("cross-host redirect leaked header %s=%q", hdr, v)
		}
	}

	// HTTPS -> HTTP downgrade must be refused.
	downgradeClient := &http.Client{
		Transport: testRoundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.URL.Scheme == "https" {
				h := make(http.Header)
				h.Set("Location", "http://mcp.example.com/downgraded")
				return &http.Response{
					StatusCode: http.StatusFound,
					Header:     h,
					Body:       io.NopCloser(strings.NewReader("")),
					Request:    r,
				}, nil
			}
			t.Errorf("followed HTTPS->HTTP downgrade to %s", r.URL.String())
			return nil, errors.New("downgrade should have been blocked")
		}),
	}
	_, err = mcpToolsList(context.Background(), MCPToolsListRequest{
		Endpoint: "https://mcp.example.com/mcp",
	}, downgradeClient)
	if err == nil {
		t.Fatalf("expected HTTPS->HTTP redirect downgrade to be rejected")
	}
}

// R5-5: Tar-pit MCP server must abort within bounded timeout even with sharedHTTPClient (Timeout==0),
// and SSE responses must return on first JSON-RPC event without hanging for EOF.
func TestMCPTarPitTimeoutAndSSEFirstEvent(t *testing.T) {
	t.Run("tar-pit aborts with default timeout when sharedHTTPClient has Timeout==0", func(t *testing.T) {
		// Verify a context deadline is attached even when ctx=Background() and client=sharedHTTPClient.
		var sawDeadline bool
		var remaining time.Duration
		zeroTimeoutClient := &http.Client{
			Transport: testRoundTripFunc(func(r *http.Request) (*http.Response, error) {
				if dl, ok := r.Context().Deadline(); ok {
					sawDeadline = true
					remaining = time.Until(dl)
				}
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": []string{"application/json"}},
					Body:       io.NopCloser(strings.NewReader(`{"jsonrpc":"2.0","id":1,"result":{"tools":[]}}`)),
				}, nil
			}),
		}
		_, err := mcpToolsList(context.Background(), MCPToolsListRequest{Endpoint: "https://mcp.example.com/mcp"}, zeroTimeoutClient)
		if err != nil {
			t.Fatalf("mcpToolsList: %v", err)
		}
		if !sawDeadline || remaining <= 0 || remaining > 25*time.Second {
			t.Fatalf("expected mcpToolsList to enforce ~20s default context deadline, sawDeadline=%v remaining=%v", sawDeadline, remaining)
		}

		// Also verify real tar-pit server aborts promptly with a short context timeout.
		blockCh := make(chan struct{})
		tarpit := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			select {
			case <-blockCh:
			case <-r.Context().Done():
			}
		}))
		defer func() {
			close(blockCh)
			tarpit.Close()
		}()

		ctx, cancel := context.WithTimeout(context.Background(), 120*time.Millisecond)
		defer cancel()
		t0 := time.Now()
		_, err = mcpToolsList(ctx, MCPToolsListRequest{Endpoint: tarpit.URL + "/mcp"}, &http.Client{})
		if err == nil {
			t.Fatalf("expected timeout error from tar-pit MCP server")
		}
		if elapsed := time.Since(t0); elapsed > 600*time.Millisecond {
			t.Fatalf("tar-pit abort took %v, want <600ms", elapsed)
		}
	})

	t.Run("SSE returns on first JSON-RPC event without waiting for EOF", func(t *testing.T) {
		releaseStream := make(chan struct{})
		sseSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			switch body["method"] {
			case "initialize":
				w.Header().Set("Mcp-Session-Id", "sid-sse-1")
				w.Header().Set("Content-Type", "application/json")
				_ = json.NewEncoder(w).Encode(map[string]any{
					"jsonrpc": "2.0", "id": 1,
					"result": map[string]any{"serverInfo": map[string]any{"name": "SSE MCP"}},
				})
			case "notifications/initialized":
				w.WriteHeader(http.StatusAccepted)
			case "tools/list":
				w.Header().Set("Content-Type", "text/event-stream")
				flusher, _ := w.(http.Flusher)
				_, _ = fmt.Fprint(w, "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{\"tools\":[{\"name\":\"fast-tool\"}]}}\n\n")
				if flusher != nil {
					flusher.Flush()
				}
				// Hold the stream open indefinitely (never send EOF until test finishes).
				select {
				case <-releaseStream:
				case <-r.Context().Done():
				}
			}
		}))
		defer func() {
			close(releaseStream)
			sseSrv.Close()
		}()

		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		t0 := time.Now()
		listed, err := mcpToolsList(ctx, MCPToolsListRequest{Endpoint: sseSrv.URL + "/mcp"}, sseSrv.Client())
		if err != nil {
			t.Fatalf("mcpToolsList over open SSE failed: %v", err)
		}
		if len(listed.Tools) != 1 || listed.Tools[0].Name != "fast-tool" {
			t.Fatalf("unexpected SSE tools list: %+v", listed)
		}
		if elapsed := time.Since(t0); elapsed > 500*time.Millisecond {
			t.Fatalf("SSE tools/list took %v (likely waited for EOF), want <500ms", elapsed)
		}
	})
}

// R5-12: MCP error bodies must scrub sensitive tokens and clip to <=300 runes.
func TestMCPErrorBodiesScrubbedAndClipped(t *testing.T) {
	secretPayload := fmt.Sprintf(
		`{"error":"invalid","access_token":"at_SUPER_SECRET_123","refresh_token":"rt_SUPER_SECRET_456","client_secret":"cs_SUPER_SECRET_789","note":"Bearer bearer_SECRET_ABC and `+"sk-"+`liveSecretKey987654 %s"}`,
		strings.Repeat("x", 1000),
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(secretPayload))
	}))
	defer srv.Close()

	assertClean := func(t *testing.T, name string, err error) {
		t.Helper()
		if err == nil {
			t.Fatalf("%s: expected error, got nil", name)
		}
		msg := err.Error()
		for _, secret := range []string{"at_SUPER_SECRET_123", "rt_SUPER_SECRET_456", "cs_SUPER_SECRET_789", "bearer_SECRET_ABC", "sk-" + "liveSecretKey987654"} {
			if strings.Contains(msg, secret) {
				t.Fatalf("%s leaked secret %q in error: %s", name, secret, msg)
			}
		}
		// Prefix ("client registration failed (HTTP 400): " etc.) is ~40 runes; body must be <=300 runes.
		if n := utf8.RuneCountInString(msg); n > 360 {
			t.Fatalf("%s error too long (%d runes > 360): %s", name, n, msg)
		}
	}

	_, _, err := registerMCPClient(context.Background(), srv.Client(), srv.URL+"/dcr", "Voxt", "http://127.0.0.1:1234/cb")
	assertClean(t, "registerMCPClient", err)

	_, err = postMCPTokenForm(context.Background(), srv.Client(), srv.URL+"/token", "cli", "sec", "", url.Values{"grant_type": {"refresh_token"}})
	assertClean(t, "postMCPTokenForm", err)

	_, _, err = postMCP(context.Background(), srv.Client(), srv.URL+"/mcp", nil, "", false, map[string]any{"jsonrpc": "2.0"})
	assertClean(t, "postMCP/mcpHTTPError", err)
}

// R5-8: streamCancel must respect context timeout when a stuck ASR stream never closes Events().
type stuckStream struct {
	events chan asr.Event
	closed atomic.Bool
}

func (s *stuckStream) Send([]byte) error        { return nil }
func (s *stuckStream) Finish() error            { return nil }
func (s *stuckStream) Close()                   { s.closed.Store(true) } // intentionally does NOT close events!
func (s *stuckStream) Events() <-chan asr.Event { return s.events }

func TestStreamCancelRespectsContextTimeout(t *testing.T) {
	stuck := &stuckStream{events: make(chan asr.Event)}
	defer close(stuck.events) // release background readLoop after test finishes

	var calls Calls
	calls.newASR = func(req StreamStartRequest, client *http.Client) (asr.Provider, error) {
		return &fakeStreamer{onOpen: func(context.Context, asr.StreamRequest) (asr.Stream, error) {
			return stuck, nil
		}}, nil
	}

	startParams, _ := json.Marshal(StreamStartRequest{Preset: "doubao"})
	startRes, startErr := decodeReply[StreamStartResult](t, calls.Call("stuck-start", MethodStreamStart, startParams))
	if startErr != nil || !startRes.Streaming {
		t.Fatalf("start failed: %+v %+v", startRes, startErr)
	}

	// Cancel the streamCancel RPC itself after 80ms; it must unblock instead of deadlocking forever.
	cancelParams, _ := json.Marshal(StreamCancelRequest{StreamID: startRes.StreamID})
	doneCh := make(chan []byte, 1)
	t0 := time.Now()
	go func() {
		doneCh <- calls.Call("stuck-cancel", MethodStreamCancel, cancelParams)
	}()
	time.Sleep(80 * time.Millisecond)
	calls.Cancel("stuck-cancel")

	select {
	case <-doneCh:
		if elapsed := time.Since(t0); elapsed > 500*time.Millisecond {
			t.Fatalf("streamCancel took %v after ctx cancel, want <500ms", elapsed)
		}
	case <-time.After(1 * time.Second):
		t.Fatalf("streamCancel deadlocked >1s on stuck stream")
	}
	if !stuck.closed.Load() {
		t.Fatalf("expected underlying stream Close() to be called")
	}
}

// R5-6: MiniMax LLM and Speech presets must agree on default region/host.
func TestMiniMaxPresetsConsistentRegion(t *testing.T) {
	llmPreset, ok := llm.LookupPreset("minimax")
	if !ok {
		t.Fatal("missing minimax LLM preset")
	}
	speechPreset, ok := providers.LookupSpeech("minimax")
	if !ok {
		t.Fatal("missing minimax speech preset")
	}
	lu, err := url.Parse(llmPreset.BaseURL)
	if err != nil {
		t.Fatalf("parse LLM baseURL: %v", err)
	}
	su, err := url.Parse(speechPreset.Endpoint)
	if err != nil {
		t.Fatalf("parse speech endpoint: %v", err)
	}
	if !strings.EqualFold(lu.Hostname(), su.Hostname()) {
		t.Fatalf("MiniMax region split: LLM host=%q vs Speech host=%q", lu.Hostname(), su.Hostname())
	}
}

type testRoundTripFunc func(*http.Request) (*http.Response, error)

func (f testRoundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

// Ensure unused imports stay clean if needed.
var _ = bytes.NewReader
var _ sync.Mutex

// R5-8: Panics inside readLoop and meetingSummarizeStart goroutines must recover cleanly
// instead of aborting the host process.
type panickingEventsStream struct {
	closed atomic.Bool
}

func (s *panickingEventsStream) Send([]byte) error        { return nil }
func (s *panickingEventsStream) Finish() error            { return nil }
func (s *panickingEventsStream) Close()                   { s.closed.Store(true) }
func (s *panickingEventsStream) Events() <-chan asr.Event { panic("simulated readLoop panic") }

func TestSpawnedGoroutinesRecoverPanics(t *testing.T) {
	t.Run("stream readLoop panic recovers and closes done", func(t *testing.T) {
		ps := &panickingEventsStream{}
		var calls Calls
		calls.newASR = func(req StreamStartRequest, client *http.Client) (asr.Provider, error) {
			return &fakeStreamer{onOpen: func(context.Context, asr.StreamRequest) (asr.Stream, error) {
				return ps, nil
			}}, nil
		}
		startParams, _ := json.Marshal(StreamStartRequest{Preset: "doubao"})
		startRes, startErr := decodeReply[StreamStartResult](t, calls.Call("pan-s", MethodStreamStart, startParams))
		if startErr != nil || !startRes.Streaming {
			t.Fatalf("start failed: %+v %+v", startRes, startErr)
		}
		finParams, _ := json.Marshal(StreamFinishRequest{StreamID: startRes.StreamID})
		_, finErr := decodeReply[SpeechResult](t, calls.Call("pan-f", MethodStreamFinish, finParams))
		if finErr == nil || !strings.Contains(finErr.Message, "simulated readLoop panic") {
			t.Fatalf("expected recovered readLoop panic error, got %+v", finErr)
		}
	})

	t.Run("meetingSummarizeStart goroutine panic recovers and marks job done with internal error", func(t *testing.T) {
		panicClient := &http.Client{
			Transport: testRoundTripFunc(func(*http.Request) (*http.Response, error) {
				panic("simulated meeting transport panic")
			}),
		}
		calls := &Calls{HTTP: panicClient}
		startParams, _ := json.Marshal(MeetingSummaryRequest{
			Transcript: "Alice: let's ship.",
			Provider:   Provider{Preset: "custom", BaseURL: "https://example.com/v1", Model: "m1", Key: "k1"},
		})
		startRes, startErr := decodeReply[MeetingSummaryStartResult](t, calls.Call("pan-ms", MethodMeetingSummarizeStart, startParams))
		if startErr != nil || startRes.JobID == "" {
			t.Fatalf("start failed: %+v %+v", startRes, startErr)
		}
		pollParams, _ := json.Marshal(MeetingSummaryPollRequest{JobID: startRes.JobID, AfterSeq: 0, WaitMS: 2000})
		pollRes, pollErr := decodeReply[MeetingSummaryPollResult](t, calls.Call("pan-mp", MethodMeetingSummarizePoll, pollParams))
		if pollErr != nil {
			t.Fatalf("poll rpc error: %+v", pollErr)
		}
		if !pollRes.Done || pollRes.ErrorCode != CodeInternal || !strings.Contains(pollRes.Error, "simulated meeting transport panic") {
			t.Fatalf("expected recovered panic on poll, got %+v", pollRes)
		}
	})
}

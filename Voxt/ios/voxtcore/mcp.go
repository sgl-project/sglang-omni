package voxtcore

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

const (
	MethodMCPOAuthStart    = "mcp.oauth.start"
	MethodMCPOAuthWait     = "mcp.oauth.wait"
	MethodMCPOAuthExchange = "mcp.oauth.exchange"
	MethodMCPOAuthRefresh  = "mcp.oauth.refresh"
	MethodMCPOAuthCancel   = "mcp.oauth.cancel"
	MethodMCPToolsList     = "mcp.tools.list"
	MethodMCPToolsCall     = "mcp.tools.call"

	mcpProtocolVersion  = "2025-03-26"
	maxMCPResponseBytes = 2 << 20 // 2 MiB mobile memory ceiling
	defaultMCPTimeout   = 20 * time.Second
)

type MCPOAuthStartRequest struct {
	Endpoint     string `json:"endpoint"`
	ClientName   string `json:"clientName,omitempty"`
	ClientID     string `json:"clientID,omitempty"`
	ClientSecret string `json:"clientSecret,omitempty"`
}

type MCPOAuthStartResult struct {
	SessionID     string `json:"sessionID"`
	AuthorizeURL  string `json:"authorizeURL"`
	RedirectURI   string `json:"redirectURI"`
	State         string `json:"state"`
	Verifier      string `json:"verifier"`
	ClientID      string `json:"clientID"`
	ClientSecret  string `json:"clientSecret,omitempty"`
	TokenEndpoint string `json:"tokenEndpoint"`
	Resource      string `json:"resource,omitempty"`
}

type MCPOAuthWaitRequest struct {
	SessionID string `json:"sessionID"`
}

type MCPOAuthExchangeRequest struct {
	SessionID     string `json:"sessionID,omitempty"`
	Input         string `json:"input"`
	TokenEndpoint string `json:"tokenEndpoint,omitempty"`
	ClientID      string `json:"clientID,omitempty"`
	ClientSecret  string `json:"clientSecret,omitempty"`
	RedirectURI   string `json:"redirectURI,omitempty"`
	State         string `json:"state,omitempty"`
	Verifier      string `json:"verifier,omitempty"`
	Resource      string `json:"resource,omitempty"`
}

type MCPOAuthRefreshRequest struct {
	TokenEndpoint string `json:"tokenEndpoint"`
	ClientID      string `json:"clientID"`
	ClientSecret  string `json:"clientSecret,omitempty"`
	RefreshToken  string `json:"refreshToken"`
	Resource      string `json:"resource,omitempty"`
}

type MCPOAuthCancelRequest struct {
	SessionID string `json:"sessionID,omitempty"`
}

type MCPOAuthTokenResult struct {
	AccessToken   string `json:"accessToken"`
	RefreshToken  string `json:"refreshToken,omitempty"`
	TokenType     string `json:"tokenType,omitempty"`
	ExpiresAt     int64  `json:"expiresAt,omitempty"`
	Scope         string `json:"scope,omitempty"`
	TokenEndpoint string `json:"tokenEndpoint,omitempty"`
	ClientID      string `json:"clientID,omitempty"`
	ClientSecret  string `json:"clientSecret,omitempty"`
	Resource      string `json:"resource,omitempty"`
}

type MCPToolsListRequest struct {
	Endpoint string            `json:"endpoint"`
	Headers  map[string]string `json:"headers,omitempty"`
}

type MCPToolInfo struct {
	Name            string `json:"name"`
	Title           string `json:"title,omitempty"`
	Description     string `json:"description,omitempty"`
	InputSchemaJSON string `json:"inputSchemaJSON,omitempty"`
	ReadOnlyHint    bool   `json:"readOnlyHint,omitempty"`
	DestructiveHint bool   `json:"destructiveHint,omitempty"`
}

type MCPToolsListResult struct {
	ServerName   string        `json:"serverName,omitempty"`
	Tools        []MCPToolInfo `json:"tools"`
	Unauthorized bool          `json:"unauthorized,omitempty"`
}

type MCPToolsCallRequest struct {
	Endpoint      string            `json:"endpoint"`
	Headers       map[string]string `json:"headers,omitempty"`
	ToolName      string            `json:"toolName"`
	ArgumentsJSON string            `json:"argumentsJSON,omitempty"`
}

type MCPToolsCallResult struct {
	ResultJSON   string `json:"resultJSON,omitempty"`
	IsError      bool   `json:"isError,omitempty"`
	Unauthorized bool   `json:"unauthorized,omitempty"`
}

type mcpHTTPError struct {
	status          int
	wwwAuthenticate string
	body            string
}

func (e *mcpHTTPError) Error() string {
	return fmt.Sprintf("MCP HTTP %d: %s", e.status, strings.TrimSpace(e.body))
}

func validateMCPEndpoint(raw string) error {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return errors.New("MCP endpoint is required")
	}
	u, err := url.Parse(trimmed)
	if err != nil {
		return fmt.Errorf("invalid MCP endpoint: %w", err)
	}
	if u.User != nil {
		return errors.New("MCP endpoint must not embed credentials")
	}
	scheme := strings.ToLower(u.Scheme)
	host := strings.ToLower(u.Hostname())
	if host == "" {
		return errors.New("MCP endpoint host is required")
	}
	if scheme == "https" {
		return nil
	}
	if scheme == "http" && (host == "localhost" || host == "127.0.0.1" || host == "::1") {
		return nil
	}
	return errors.New("remote MCP endpoint must use https://")
}

type pendingMCPLogin struct {
	id            string
	redirectURI   string
	state         string
	verifier      string
	clientID      string
	clientSecret  string
	tokenEndpoint string
	resource      string
	resultCh      chan codexCallbackResult
	closeFn       func()
}

var mcpLoginMu sync.Mutex
var pendingMCPLogins = map[string]*pendingMCPLogin{}

type discoveredMCPOAuth struct {
	resource              string
	authorizationEndpoint string
	tokenEndpoint         string
	registrationEndpoint  string
	scope                 string
}

var mcpWWWAuthRE = regexp.MustCompile(`([a-zA-Z0-9_]+)="([^"]*)"`)

func discoverMCPOAuth(ctx context.Context, client *http.Client, endpoint string) (discoveredMCPOAuth, error) {
	if err := validateMCPEndpoint(endpoint); err != nil {
		return discoveredMCPOAuth{}, err
	}
	if client == nil {
		client = &http.Client{Timeout: defaultMCPTimeout}
	}
	endpoint = strings.TrimSpace(endpoint)
	u, err := url.Parse(endpoint)
	if err != nil {
		return discoveredMCPOAuth{}, err
	}
	origin := u.Scheme + "://" + u.Host

	var prmCandidates []string
	var scopeFromHeader string

	initBody := map[string]any{
		"jsonrpc": "2.0",
		"id":      1,
		"method":  "initialize",
		"params": map[string]any{
			"protocolVersion": mcpProtocolVersion,
			"capabilities":    map[string]any{},
			"clientInfo":      map[string]any{"name": "voxt-ios", "version": "1.0"},
		},
	}
	_, _, probeErr := postMCP(ctx, client, endpoint, nil, "", false, initBody)
	var httpErr *mcpHTTPError
	if errors.As(probeErr, &httpErr) && httpErr.wwwAuthenticate != "" {
		for _, m := range mcpWWWAuthRE.FindAllStringSubmatch(httpErr.wwwAuthenticate, -1) {
			if len(m) == 3 {
				switch strings.ToLower(m[1]) {
				case "resource_metadata":
					if v := strings.TrimSpace(m[2]); v != "" {
						prmCandidates = append(prmCandidates, v)
					}
				case "scope":
					scopeFromHeader = strings.TrimSpace(m[2])
				}
			}
		}
	}

	cleanPath := strings.TrimSuffix(u.Path, "/")
	if cleanPath != "" {
		prmCandidates = append(prmCandidates, origin+"/.well-known/oauth-protected-resource"+cleanPath)
	}
	prmCandidates = append(prmCandidates, origin+"/.well-known/oauth-protected-resource")

	var prm struct {
		Resource             string   `json:"resource"`
		AuthorizationServers []string `json:"authorization_servers"`
		ScopesSupported      []string `json:"scopes_supported"`
	}
	for _, cand := range uniqueStrings(prmCandidates) {
		if fetchMCPJSON(ctx, client, cand, &prm) == nil && len(prm.AuthorizationServers) > 0 {
			break
		}
	}

	authServers := prm.AuthorizationServers
	if len(authServers) == 0 {
		authServers = []string{origin}
	}

	var asCandidates []string
	for _, srv := range authServers {
		asCandidates = append(asCandidates, rfc8414Candidates(srv)...)
	}

	var asMeta struct {
		AuthorizationEndpoint string   `json:"authorization_endpoint"`
		TokenEndpoint         string   `json:"token_endpoint"`
		RegistrationEndpoint  string   `json:"registration_endpoint"`
		ScopesSupported       []string `json:"scopes_supported"`
	}
	found := false
	for _, cand := range uniqueStrings(asCandidates) {
		if fetchMCPJSON(ctx, client, cand, &asMeta) == nil && asMeta.AuthorizationEndpoint != "" && asMeta.TokenEndpoint != "" {
			found = true
			break
		}
	}
	if !found {
		return discoveredMCPOAuth{}, fmt.Errorf("OAuth discovery failed for %s — try connecting with a token instead", endpoint)
	}

	scope := scopeFromHeader
	if scope == "" && len(prm.ScopesSupported) > 0 {
		scope = strings.Join(prm.ScopesSupported, " ")
	}
	if scope == "" && len(asMeta.ScopesSupported) > 0 {
		scope = strings.Join(asMeta.ScopesSupported, " ")
	}
	resource := prm.Resource
	if resource == "" {
		resource = endpoint
	}
	return discoveredMCPOAuth{
		resource:              resource,
		authorizationEndpoint: asMeta.AuthorizationEndpoint,
		tokenEndpoint:         asMeta.TokenEndpoint,
		registrationEndpoint:  asMeta.RegistrationEndpoint,
		scope:                 scope,
	}, nil
}

// rfc8414Candidates prioritizes RFC 8414 Section 3.1 path-insertion (required by
// Feishu & Lark path-scoped issuers like https://accounts.feishu.cn/mcp).
func rfc8414Candidates(issuer string) []string {
	u, err := url.Parse(strings.TrimSpace(issuer))
	if err != nil || u.Host == "" {
		return nil
	}
	origin := u.Scheme + "://" + u.Host
	p := strings.TrimSuffix(u.Path, "/")
	if p == "" {
		return []string{
			origin + "/.well-known/oauth-authorization-server",
			origin + "/.well-known/openid-configuration",
		}
	}
	return []string{
		origin + "/.well-known/oauth-authorization-server" + p,
		origin + "/.well-known/openid-configuration" + p,
		origin + p + "/.well-known/openid-configuration",
		origin + p + "/.well-known/oauth-authorization-server",
	}
}

func uniqueStrings(in []string) []string {
	seen := make(map[string]struct{}, len(in))
	out := make([]string, 0, len(in))
	for _, s := range in {
		if s == "" {
			continue
		}
		if _, ok := seen[s]; ok {
			continue
		}
		seen[s] = struct{}{}
		out = append(out, s)
	}
	return out
}

func fetchMCPJSON(ctx context.Context, client *http.Client, targetURL string, out any) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, targetURL, nil)
	if err != nil {
		return err
	}
	req.Header.Set("Accept", "application/json")
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return fmt.Errorf("http %d", resp.StatusCode)
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 512<<10))
	if err != nil {
		return err
	}
	return json.Unmarshal(raw, out)
}

func registerMCPClient(ctx context.Context, client *http.Client, regURL, clientName, redirectURI string) (string, string, error) {
	if strings.TrimSpace(regURL) == "" {
		return "", "", errors.New("server does not advertise dynamic client registration")
	}
	if strings.TrimSpace(clientName) == "" {
		clientName = "Voxt iOS"
	}
	body, _ := json.Marshal(map[string]any{
		"client_name":                clientName,
		"redirect_uris":              []string{redirectURI},
		"grant_types":                []string{"authorization_code", "refresh_token"},
		"response_types":             []string{"code"},
		"token_endpoint_auth_method": "none",
	})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, regURL, bytes.NewReader(body))
	if err != nil {
		return "", "", err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")
	resp, err := client.Do(req)
	if err != nil {
		return "", "", err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 256<<10))
	if err != nil {
		return "", "", err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", "", fmt.Errorf("client registration failed (HTTP %d): %s", resp.StatusCode, strings.TrimSpace(string(raw)))
	}
	var out struct {
		ClientID     string `json:"client_id"`
		ClientSecret string `json:"client_secret"`
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		return "", "", err
	}
	if strings.TrimSpace(out.ClientID) == "" {
		return "", "", errors.New("client registration returned empty client_id")
	}
	return out.ClientID, out.ClientSecret, nil
}

func mcpOAuthStart(ctx context.Context, req MCPOAuthStartRequest, client *http.Client) (MCPOAuthStartResult, error) {
	if client == nil {
		client = &http.Client{Timeout: defaultMCPTimeout}
	}
	meta, err := discoverMCPOAuth(ctx, client, req.Endpoint)
	if err != nil {
		return MCPOAuthStartResult{}, &Error{Code: CodeConfig, Message: err.Error()}
	}

	verifierBytes := make([]byte, 32)
	if _, err := rand.Read(verifierBytes); err != nil {
		return MCPOAuthStartResult{}, err
	}
	stateBytes := make([]byte, 16)
	if _, err := rand.Read(stateBytes); err != nil {
		return MCPOAuthStartResult{}, err
	}
	idBytes := make([]byte, 8)
	if _, err := rand.Read(idBytes); err != nil {
		return MCPOAuthStartResult{}, err
	}

	verifier := base64.RawURLEncoding.EncodeToString(verifierBytes)
	sum := sha256.Sum256([]byte(verifier))
	challenge := base64.RawURLEncoding.EncodeToString(sum[:])
	state := hex.EncodeToString(stateBytes)
	sessionID := "mcp-" + hex.EncodeToString(idBytes)

	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		return MCPOAuthStartResult{}, err
	}
	port := ln.Addr().(*net.TCPAddr).Port
	redirectURI := fmt.Sprintf("http://127.0.0.1:%d/oauth/callback", port)

	clientID := strings.TrimSpace(req.ClientID)
	clientSecret := strings.TrimSpace(req.ClientSecret)
	if meta.registrationEndpoint != "" {
		cid, csec, regErr := registerMCPClient(ctx, client, meta.registrationEndpoint, req.ClientName, redirectURI)
		if regErr != nil {
			if clientID == "" {
				_ = ln.Close()
				return MCPOAuthStartResult{}, &Error{Code: CodeConfig, Message: regErr.Error()}
			}
		} else {
			clientID, clientSecret = cid, csec
		}
	} else if clientID == "" {
		_ = ln.Close()
		return MCPOAuthStartResult{}, &Error{Code: CodeConfig, Message: "server does not advertise dynamic client registration"}
	}

	authURLParsed, err := url.Parse(meta.authorizationEndpoint)
	if err != nil {
		_ = ln.Close()
		return MCPOAuthStartResult{}, err
	}
	q := authURLParsed.Query()
	q.Set("response_type", "code")
	q.Set("client_id", clientID)
	q.Set("redirect_uri", redirectURI)
	q.Set("code_challenge", challenge)
	q.Set("code_challenge_method", "S256")
	q.Set("state", state)
	if meta.scope != "" {
		q.Set("scope", meta.scope)
	}
	if meta.resource != "" {
		q.Set("resource", meta.resource)
	}
	authURLParsed.RawQuery = q.Encode()

	pending := &pendingMCPLogin{
		id:            sessionID,
		redirectURI:   redirectURI,
		state:         state,
		verifier:      verifier,
		clientID:      clientID,
		clientSecret:  clientSecret,
		tokenEndpoint: meta.tokenEndpoint,
		resource:      meta.resource,
		resultCh:      make(chan codexCallbackResult, 1),
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/oauth/callback", func(w http.ResponseWriter, r *http.Request) {
		rq := r.URL.Query()
		if errStr := rq.Get("error"); errStr != "" {
			desc := rq.Get("error_description")
			if desc == "" {
				desc = errStr
			}
			deliverCodex(pending.resultCh, codexCallbackResult{err: fmt.Errorf("authorization declined: %s", desc)})
			writeLoopbackPage(w, http.StatusBadRequest, "Connection cancelled. You can close this page.")
			return
		}
		if rq.Get("state") != state {
			writeLoopbackPage(w, http.StatusBadRequest, "Invalid authorization state.")
			return
		}
		code := strings.TrimSpace(rq.Get("code"))
		if code == "" {
			deliverCodex(pending.resultCh, codexCallbackResult{err: errors.New("missing authorization code")})
			writeLoopbackPage(w, http.StatusBadRequest, "Missing authorization code.")
			return
		}
		deliverCodex(pending.resultCh, codexCallbackResult{code: code})
		writeLoopbackPage(w, http.StatusOK, "Connected to Voxt. Returning to the app…")
	})
	srv := &http.Server{Handler: mux, ReadHeaderTimeout: 10 * time.Second}
	var once sync.Once
	pending.closeFn = func() {
		once.Do(func() {
			sctx, cancel := context.WithTimeout(context.Background(), time.Second)
			defer cancel()
			_ = srv.Shutdown(sctx)
		})
	}
	go func() { _ = srv.Serve(ln) }()

	mcpLoginMu.Lock()
	for k, old := range pendingMCPLogins {
		old.closeFn()
		delete(pendingMCPLogins, k)
	}
	pendingMCPLogins[sessionID] = pending
	mcpLoginMu.Unlock()

	return MCPOAuthStartResult{
		SessionID:     sessionID,
		AuthorizeURL:  authURLParsed.String(),
		RedirectURI:   redirectURI,
		State:         state,
		Verifier:      verifier,
		ClientID:      clientID,
		ClientSecret:  clientSecret,
		TokenEndpoint: meta.tokenEndpoint,
		Resource:      meta.resource,
	}, nil
}

func mcpOAuthWait(ctx context.Context, req MCPOAuthWaitRequest, client *http.Client) (MCPOAuthTokenResult, error) {
	mcpLoginMu.Lock()
	pending := pendingMCPLogins[req.SessionID]
	mcpLoginMu.Unlock()
	if pending == nil {
		return MCPOAuthTokenResult{}, &Error{Code: CodeParams, Message: "unknown or expired OAuth session"}
	}
	defer func() {
		pending.closeFn()
		mcpLoginMu.Lock()
		delete(pendingMCPLogins, req.SessionID)
		mcpLoginMu.Unlock()
	}()

	waitCtx, cancel := context.WithTimeout(ctx, 5*time.Minute)
	defer cancel()
	select {
	case res := <-pending.resultCh:
		if res.err != nil {
			return MCPOAuthTokenResult{}, res.err
		}
		return exchangeMCPToken(ctx, client, pending.tokenEndpoint, pending.clientID, pending.clientSecret, res.code, pending.redirectURI, pending.verifier, pending.resource)
	case <-waitCtx.Done():
		return MCPOAuthTokenResult{}, waitCtx.Err()
	}
}

func mcpOAuthExchange(ctx context.Context, req MCPOAuthExchangeRequest, client *http.Client) (MCPOAuthTokenResult, error) {
	tokenEndpoint := strings.TrimSpace(req.TokenEndpoint)
	clientID := strings.TrimSpace(req.ClientID)
	clientSecret := strings.TrimSpace(req.ClientSecret)
	redirectURI := strings.TrimSpace(req.RedirectURI)
	verifier := strings.TrimSpace(req.Verifier)
	expectedState := strings.TrimSpace(req.State)
	resource := strings.TrimSpace(req.Resource)

	if req.SessionID != "" {
		mcpLoginMu.Lock()
		pending := pendingMCPLogins[req.SessionID]
		if pending != nil {
			delete(pendingMCPLogins, req.SessionID)
		}
		mcpLoginMu.Unlock()
		if pending != nil {
			pending.closeFn()
			if tokenEndpoint == "" {
				tokenEndpoint = pending.tokenEndpoint
			}
			if clientID == "" {
				clientID = pending.clientID
			}
			if clientSecret == "" {
				clientSecret = pending.clientSecret
			}
			if redirectURI == "" {
				redirectURI = pending.redirectURI
			}
			if verifier == "" {
				verifier = pending.verifier
			}
			if expectedState == "" {
				expectedState = pending.state
			}
			if resource == "" {
				resource = pending.resource
			}
		}
	}

	code, _, err := parseOAuthCallbackInput(req.Input, expectedState)
	if err != nil {
		return MCPOAuthTokenResult{}, &Error{Code: CodeParams, Message: err.Error()}
	}
	return exchangeMCPToken(ctx, client, tokenEndpoint, clientID, clientSecret, code, redirectURI, verifier, resource)
}

func exchangeMCPToken(ctx context.Context, client *http.Client, tokenEndpoint, clientID, clientSecret, code, redirectURI, verifier, resource string) (MCPOAuthTokenResult, error) {
	form := url.Values{
		"grant_type":    {"authorization_code"},
		"client_id":     {clientID},
		"code":          {code},
		"redirect_uri":  {redirectURI},
		"code_verifier": {verifier},
	}
	if clientSecret != "" {
		form.Set("client_secret", clientSecret)
	}
	if resource != "" {
		form.Set("resource", resource)
	}
	return postMCPTokenForm(ctx, client, tokenEndpoint, clientID, clientSecret, resource, form)
}

func mcpOAuthRefresh(ctx context.Context, req MCPOAuthRefreshRequest, client *http.Client) (MCPOAuthTokenResult, error) {
	if strings.TrimSpace(req.TokenEndpoint) == "" || strings.TrimSpace(req.RefreshToken) == "" {
		return MCPOAuthTokenResult{}, &Error{Code: CodeParams, Message: "missing tokenEndpoint or refreshToken"}
	}
	form := url.Values{
		"grant_type":    {"refresh_token"},
		"client_id":     {req.ClientID},
		"refresh_token": {req.RefreshToken},
	}
	if req.ClientSecret != "" {
		form.Set("client_secret", req.ClientSecret)
	}
	if req.Resource != "" {
		form.Set("resource", req.Resource)
	}
	out, err := postMCPTokenForm(ctx, client, req.TokenEndpoint, req.ClientID, req.ClientSecret, req.Resource, form)
	if err != nil {
		return MCPOAuthTokenResult{}, err
	}
	if out.RefreshToken == "" {
		out.RefreshToken = req.RefreshToken
	}
	return out, nil
}

func postMCPTokenForm(ctx context.Context, client *http.Client, tokenEndpoint, clientID, clientSecret, resource string, form url.Values) (MCPOAuthTokenResult, error) {
	if client == nil {
		client = &http.Client{Timeout: defaultMCPTimeout}
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, tokenEndpoint, strings.NewReader(form.Encode()))
	if err != nil {
		return MCPOAuthTokenResult{}, err
	}
	httpReq.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	httpReq.Header.Set("Accept", "application/json")
	resp, err := client.Do(httpReq)
	if err != nil {
		return MCPOAuthTokenResult{}, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 256<<10))
	if err != nil {
		return MCPOAuthTokenResult{}, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return MCPOAuthTokenResult{}, &Error{Code: CodeConfig, Message: fmt.Sprintf("token exchange failed (HTTP %d): %s", resp.StatusCode, strings.TrimSpace(string(raw)))}
	}
	var parsed struct {
		AccessToken  string `json:"access_token"`
		RefreshToken string `json:"refresh_token"`
		TokenType    string `json:"token_type"`
		ExpiresIn    int64  `json:"expires_in"`
		Scope        string `json:"scope"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return MCPOAuthTokenResult{}, err
	}
	if strings.TrimSpace(parsed.AccessToken) == "" {
		return MCPOAuthTokenResult{}, errors.New("token response missing access_token")
	}
	var expiresAt int64
	if parsed.ExpiresIn > 0 {
		expiresAt = time.Now().Add(time.Duration(parsed.ExpiresIn) * time.Second).Unix()
	}
	return MCPOAuthTokenResult{
		AccessToken:   parsed.AccessToken,
		RefreshToken:  parsed.RefreshToken,
		TokenType:     parsed.TokenType,
		ExpiresAt:     expiresAt,
		Scope:         parsed.Scope,
		TokenEndpoint: tokenEndpoint,
		ClientID:      clientID,
		ClientSecret:  clientSecret,
		Resource:      resource,
	}, nil
}

func mcpOAuthCancel(req MCPOAuthCancelRequest) {
	mcpLoginMu.Lock()
	defer mcpLoginMu.Unlock()
	if req.SessionID == "" {
		for k, p := range pendingMCPLogins {
			p.closeFn()
			delete(pendingMCPLogins, k)
		}
		return
	}
	if p := pendingMCPLogins[req.SessionID]; p != nil {
		p.closeFn()
		delete(pendingMCPLogins, req.SessionID)
	}
}

type cachedMCPSession struct {
	id         string
	serverName string
	lastUsed   time.Time
}

const (
	mcpSessionIdleTTL = 5 * time.Minute
	mcpSessionMaxPool = 16
)

var (
	mcpSessionMu   sync.Mutex
	mcpSessionPool = map[string]cachedMCPSession{}
)

func mcpSessionPoolKey(endpoint string, headers map[string]string) string {
	h := sha256.New()
	_, _ = h.Write([]byte(strings.TrimSpace(endpoint)))
	_, _ = h.Write([]byte{0})
	if len(headers) > 0 {
		keys := make([]string, 0, len(headers))
		for k := range headers {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			_, _ = h.Write([]byte(strings.ToLower(k)))
			_, _ = h.Write([]byte{':'})
			_, _ = h.Write([]byte(headers[k]))
			_, _ = h.Write([]byte{0})
		}
	}
	return hex.EncodeToString(h.Sum(nil))
}

func getCachedMCPSession(key string) (cachedMCPSession, bool) {
	mcpSessionMu.Lock()
	defer mcpSessionMu.Unlock()
	sess, ok := mcpSessionPool[key]
	if !ok {
		return cachedMCPSession{}, false
	}
	if time.Since(sess.lastUsed) > mcpSessionIdleTTL {
		delete(mcpSessionPool, key)
		return cachedMCPSession{}, false
	}
	sess.lastUsed = time.Now()
	mcpSessionPool[key] = sess
	return sess, true
}

func storeCachedMCPSession(key, id, serverName string) {
	if id == "" {
		return
	}
	mcpSessionMu.Lock()
	defer mcpSessionMu.Unlock()
	now := time.Now()
	for k, s := range mcpSessionPool {
		if now.Sub(s.lastUsed) > mcpSessionIdleTTL {
			delete(mcpSessionPool, k)
		}
	}
	if len(mcpSessionPool) >= mcpSessionMaxPool {
		var oldestKey string
		var oldestTime time.Time
		for k, s := range mcpSessionPool {
			if oldestKey == "" || s.lastUsed.Before(oldestTime) {
				oldestKey = k
				oldestTime = s.lastUsed
			}
		}
		if oldestKey != "" {
			delete(mcpSessionPool, oldestKey)
		}
	}
	mcpSessionPool[key] = cachedMCPSession{id: id, serverName: serverName, lastUsed: now}
}

func evictCachedMCPSession(key string) {
	mcpSessionMu.Lock()
	delete(mcpSessionPool, key)
	mcpSessionMu.Unlock()
}

func isMCPSessionExpiredError(err error) bool {
	var he *mcpHTTPError
	if !errors.As(err, &he) {
		return false
	}
	if he.status == http.StatusNotFound {
		return true
	}
	if he.status == http.StatusBadRequest && strings.Contains(strings.ToLower(he.body), "session") {
		return true
	}
	return false
}

func mcpHandshake(ctx context.Context, client *http.Client, endpoint string, headers map[string]string) (string, string, error) {
	if err := validateMCPEndpoint(endpoint); err != nil {
		return "", "", err
	}
	initBody := map[string]any{
		"jsonrpc": "2.0",
		"id":      1,
		"method":  "initialize",
		"params": map[string]any{
			"protocolVersion": mcpProtocolVersion,
			"capabilities":    map[string]any{},
			"clientInfo":      map[string]any{"name": "voxt-ios", "version": "1.0"},
		},
	}
	resp, sid, err := postMCP(ctx, client, endpoint, headers, "", false, initBody)
	if err != nil {
		return "", "", err
	}
	var serverName string
	if res, ok := resp["result"].(map[string]any); ok {
		if info, ok := res["serverInfo"].(map[string]any); ok {
			serverName, _ = info["name"].(string)
		}
	}
	notifyBody := map[string]any{
		"jsonrpc": "2.0",
		"method":  "notifications/initialized",
	}
	_, sid2, _ := postMCP(ctx, client, endpoint, headers, sid, true, notifyBody)
	if sid2 != "" {
		sid = sid2
	}
	return sid, strings.TrimSpace(serverName), nil
}

func mcpPostWithSessionRetry(
	ctx context.Context,
	client *http.Client,
	endpoint string,
	headers map[string]string,
	payload map[string]any,
) (map[string]any, string, error) {
	key := mcpSessionPoolKey(endpoint, headers)
	var sid, serverName string
	var reused bool
	if cached, ok := getCachedMCPSession(key); ok {
		sid, serverName, reused = cached.id, cached.serverName, true
	} else {
		var err error
		sid, serverName, err = mcpHandshake(ctx, client, endpoint, headers)
		if err != nil {
			return nil, "", err
		}
		storeCachedMCPSession(key, sid, serverName)
	}
	rpcResp, newSid, err := postMCP(ctx, client, endpoint, headers, sid, false, payload)
	if err != nil && reused && isMCPSessionExpiredError(err) {
		evictCachedMCPSession(key)
		sid, serverName, err = mcpHandshake(ctx, client, endpoint, headers)
		if err != nil {
			return nil, "", err
		}
		storeCachedMCPSession(key, sid, serverName)
		rpcResp, newSid, err = postMCP(ctx, client, endpoint, headers, sid, false, payload)
	}
	if err != nil {
		return nil, "", err
	}
	if newSid != "" {
		storeCachedMCPSession(key, newSid, serverName)
	}
	return rpcResp, serverName, nil
}

func mcpToolsList(ctx context.Context, req MCPToolsListRequest, client *http.Client) (MCPToolsListResult, error) {
	if client == nil {
		client = &http.Client{Timeout: defaultMCPTimeout}
	}
	callBody := map[string]any{
		"jsonrpc": "2.0",
		"id":      2,
		"method":  "tools/list",
		"params":  map[string]any{},
	}
	rpcResp, serverName, err := mcpPostWithSessionRetry(ctx, client, req.Endpoint, req.Headers, callBody)
	if err != nil {
		if isMCPUnauthorized(err) {
			return MCPToolsListResult{Unauthorized: true, Tools: []MCPToolInfo{}}, nil
		}
		return MCPToolsListResult{}, err
	}
	if errObj, ok := rpcResp["error"].(map[string]any); ok {
		return MCPToolsListResult{}, fmt.Errorf("MCP error %v: %v", errObj["code"], errObj["message"])
	}
	resultMap, _ := rpcResp["result"].(map[string]any)
	rawTools, _ := resultMap["tools"].([]any)
	tools := make([]MCPToolInfo, 0, len(rawTools))
	for _, entry := range rawTools {
		m, ok := entry.(map[string]any)
		if !ok {
			continue
		}
		name, _ := m["name"].(string)
		if strings.TrimSpace(name) == "" {
			continue
		}
		info := MCPToolInfo{
			Name:        name,
			Title:       mcpStr(m, "title"),
			Description: mcpStr(m, "description"),
		}
		if schema, ok := m["inputSchema"]; ok && schema != nil {
			if b, err := json.Marshal(schema); err == nil {
				info.InputSchemaJSON = string(b)
			}
		}
		if ann, ok := m["annotations"].(map[string]any); ok {
			if info.Title == "" {
				info.Title = mcpStr(ann, "title")
			}
			info.ReadOnlyHint, _ = ann["readOnlyHint"].(bool)
			info.DestructiveHint, _ = ann["destructiveHint"].(bool)
		}
		tools = append(tools, info)
	}
	return MCPToolsListResult{ServerName: serverName, Tools: tools}, nil
}

func mcpToolsCall(ctx context.Context, req MCPToolsCallRequest, client *http.Client) (MCPToolsCallResult, error) {
	if client == nil {
		client = &http.Client{Timeout: 30 * time.Second}
	}
	if strings.TrimSpace(req.ToolName) == "" {
		return MCPToolsCallResult{}, &Error{Code: CodeParams, Message: "toolName is required"}
	}
	args := map[string]any{}
	if strings.TrimSpace(req.ArgumentsJSON) != "" {
		if err := json.Unmarshal([]byte(req.ArgumentsJSON), &args); err != nil {
			return MCPToolsCallResult{}, &Error{Code: CodeParams, Message: fmt.Sprintf("invalid argumentsJSON: %v", err)}
		}
	}
	callBody := map[string]any{
		"jsonrpc": "2.0",
		"id":      2,
		"method":  "tools/call",
		"params": map[string]any{
			"name":      req.ToolName,
			"arguments": args,
		},
	}
	rpcResp, _, err := mcpPostWithSessionRetry(ctx, client, req.Endpoint, req.Headers, callBody)
	if err != nil {
		if isMCPUnauthorized(err) {
			return MCPToolsCallResult{Unauthorized: true}, nil
		}
		return MCPToolsCallResult{}, err
	}
	if errObj, ok := rpcResp["error"].(map[string]any); ok {
		return MCPToolsCallResult{}, fmt.Errorf("MCP error %v: %v", errObj["code"], errObj["message"])
	}
	resultObj := rpcResp["result"]
	raw, _ := json.Marshal(resultObj)
	isErr := false
	if m, ok := resultObj.(map[string]any); ok {
		isErr, _ = m["isError"].(bool)
	}
	return MCPToolsCallResult{ResultJSON: string(raw), IsError: isErr}, nil
}

func isMCPUnauthorized(err error) bool {
	var he *mcpHTTPError
	return errors.As(err, &he) && he.status == http.StatusUnauthorized
}

func clipUTF8Runes(s string, maxRunes int) string {
	if maxRunes <= 0 || utf8.RuneCountInString(s) <= maxRunes {
		return s
	}
	runes := []rune(s)
	return string(runes[:maxRunes])
}

func mcpStr(m map[string]any, key string) string {
	v, _ := m[key].(string)
	return strings.TrimSpace(v)
}

func postMCP(
	ctx context.Context,
	client *http.Client,
	endpoint string,
	headers map[string]string,
	sessionID string,
	allowEmpty bool,
	payload map[string]any,
) (map[string]any, string, error) {
	raw, err := json.Marshal(payload)
	if err != nil {
		return nil, "", err
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(raw))
	if err != nil {
		return nil, "", err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Accept", "application/json, text/event-stream")
	httpReq.Header.Set("MCP-Protocol-Version", mcpProtocolVersion)
	if sessionID != "" {
		httpReq.Header.Set("Mcp-Session-Id", sessionID)
	}
	for k, v := range headers {
		httpReq.Header.Set(k, v)
	}
	resp, err := client.Do(httpReq)
	if err != nil {
		return nil, "", err
	}
	defer resp.Body.Close()

	bodyBytes, err := io.ReadAll(io.LimitReader(resp.Body, maxMCPResponseBytes))
	if err != nil {
		return nil, "", err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		snippet := clipUTF8Runes(string(bodyBytes), 400)
		return nil, "", &mcpHTTPError{
			status:          resp.StatusCode,
			wwwAuthenticate: resp.Header.Get("WWW-Authenticate"),
			body:            snippet,
		}
	}
	newSid := resp.Header.Get("Mcp-Session-Id")
	if newSid == "" {
		newSid = sessionID
	}
	if allowEmpty && len(bytes.TrimSpace(bodyBytes)) == 0 {
		return map[string]any{}, newSid, nil
	}
	ct := strings.ToLower(resp.Header.Get("Content-Type"))
	if strings.Contains(ct, "text/event-stream") {
		parsed, err := parseMCPSSE(bodyBytes)
		return parsed, newSid, err
	}
	var out map[string]any
	if err := json.Unmarshal(bodyBytes, &out); err != nil {
		return nil, newSid, fmt.Errorf("invalid MCP JSON: %w", err)
	}
	return out, newSid, nil
}

func parseMCPSSE(body []byte) (map[string]any, error) {
	scanner := bufio.NewScanner(bytes.NewReader(body))
	scanner.Buffer(make([]byte, 4096), 1<<20)
	var buf strings.Builder
	var last map[string]any
	flush := func() {
		if buf.Len() == 0 {
			return
		}
		var m map[string]any
		if json.Unmarshal([]byte(buf.String()), &m) == nil {
			last = m
		}
		buf.Reset()
	}
	for scanner.Scan() {
		line := scanner.Text()
		if line == "" {
			flush()
			continue
		}
		if strings.HasPrefix(line, "data:") {
			if buf.Len() > 0 {
				buf.WriteByte('\n')
			}
			buf.WriteString(strings.TrimSpace(strings.TrimPrefix(line, "data:")))
		}
	}
	flush()
	if last == nil {
		return nil, errors.New("no JSON payload in MCP SSE stream")
	}
	return last, nil
}

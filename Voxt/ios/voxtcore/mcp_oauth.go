package voxtcore

import (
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
	"strings"
	"sync"
	"time"
)

func mcpOAuthStart(ctx context.Context, req MCPOAuthStartRequest, client *http.Client) (MCPOAuthStartResult, error) {
	ctx, cancel := withDefaultTimeout(ctx, defaultMCPTimeout)
	defer cancel()
	allowLoopback := isMCPLoopbackEndpoint(req.Endpoint)
	client = mcpHTTPClient(client, allowLoopback)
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
		allowLoopback: allowLoopback,
		resultCh:      make(chan codexCallbackResult, 1),
		closed:        make(chan struct{}),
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
			close(pending.closed)
			deliverCodex(pending.resultCh, codexCallbackResult{err: context.Canceled})
			sctx, cancel := context.WithTimeout(context.Background(), time.Second)
			defer cancel()
			if srv.Shutdown(sctx) != nil {
				_ = srv.Close()
			}
		})
	}
	go func() { _ = srv.Serve(ln) }()

	var oldLogins []*pendingMCPLogin
	mcpLoginMu.Lock()
	for k, old := range pendingMCPLogins {
		oldLogins = append(oldLogins, old)
		delete(pendingMCPLogins, k)
	}
	pendingMCPLogins[sessionID] = pending
	mcpLoginMu.Unlock()
	for _, old := range oldLogins {
		old.closeFn()
	}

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
		return exchangeMCPToken(ctx, mcpHTTPClient(client, pending.allowLoopback), pending.tokenEndpoint, pending.clientID, pending.clientSecret, res.code, pending.redirectURI, pending.verifier, pending.resource)
	default:
	}
	select {
	case res := <-pending.resultCh:
		if res.err != nil {
			return MCPOAuthTokenResult{}, res.err
		}
		return exchangeMCPToken(ctx, mcpHTTPClient(client, pending.allowLoopback), pending.tokenEndpoint, pending.clientID, pending.clientSecret, res.code, pending.redirectURI, pending.verifier, pending.resource)
	case <-pending.closed:
		return MCPOAuthTokenResult{}, context.Canceled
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

	allowLoopback := false
	if req.SessionID != "" {
		mcpLoginMu.Lock()
		pending := pendingMCPLogins[req.SessionID]
		if pending != nil {
			delete(pendingMCPLogins, req.SessionID)
		}
		mcpLoginMu.Unlock()
		if pending != nil {
			pending.closeFn()
			allowLoopback = pending.allowLoopback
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
	if !allowLoopback && resource != "" {
		allowLoopback = isMCPLoopbackEndpoint(resource)
	}
	if err := validateMCPDiscoveredURL(tokenEndpoint, allowLoopback); err != nil {
		return MCPOAuthTokenResult{}, &Error{Code: CodeConfig, Message: fmt.Sprintf("unsafe OAuth tokenEndpoint: %v", err)}
	}

	code, _, err := parseOAuthCallbackInput(req.Input, expectedState)
	if err != nil {
		return MCPOAuthTokenResult{}, &Error{Code: CodeParams, Message: err.Error()}
	}
	return exchangeMCPToken(ctx, mcpHTTPClient(client, allowLoopback), tokenEndpoint, clientID, clientSecret, code, redirectURI, verifier, resource)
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
	allowLoopback := req.Resource != "" && isMCPLoopbackEndpoint(req.Resource)
	if err := validateMCPDiscoveredURL(req.TokenEndpoint, allowLoopback); err != nil {
		return MCPOAuthTokenResult{}, &Error{Code: CodeConfig, Message: fmt.Sprintf("unsafe OAuth tokenEndpoint: %v", err)}
	}
	client = mcpHTTPClient(client, allowLoopback)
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
	ctx, cancel := withDefaultTimeout(ctx, defaultMCPTimeout)
	defer cancel()
	client = mcpHTTPClient(client, isMCPLoopbackEndpoint(tokenEndpoint) || isMCPLoopbackEndpoint(resource))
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
		return MCPOAuthTokenResult{}, &Error{Code: CodeConfig, Message: fmt.Sprintf("token exchange failed (HTTP %d): %s", resp.StatusCode, scrubAndClipMCPErrorBody(string(raw)))}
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
	var toClose []*pendingMCPLogin
	mcpLoginMu.Lock()
	if req.SessionID == "" {
		for k, p := range pendingMCPLogins {
			toClose = append(toClose, p)
			delete(pendingMCPLogins, k)
		}
	} else if p := pendingMCPLogins[req.SessionID]; p != nil {
		toClose = append(toClose, p)
		delete(pendingMCPLogins, req.SessionID)
	}
	mcpLoginMu.Unlock()
	for _, p := range toClose {
		if p.closeFn != nil {
			p.closeFn()
		}
	}
}

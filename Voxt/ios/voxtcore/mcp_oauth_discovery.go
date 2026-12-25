package voxtcore

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"regexp"
	"strings"
	"sync"
)

type pendingMCPLogin struct {
	id            string
	redirectURI   string
	state         string
	verifier      string
	clientID      string
	clientSecret  string
	tokenEndpoint string
	resource      string
	allowLoopback bool
	resultCh      chan codexCallbackResult
	closed        chan struct{}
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
	ctx, cancel := withDefaultTimeout(ctx, defaultMCPTimeout)
	defer cancel()
	endpoint = strings.TrimSpace(endpoint)
	allowLoopback := isMCPLoopbackEndpoint(endpoint)
	client = mcpHTTPClient(client, allowLoopback)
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
						if err := validateMCPDiscoveredURL(v, allowLoopback); err != nil {
							return discoveredMCPOAuth{}, fmt.Errorf("unsafe OAuth resource_metadata URL: %w", err)
						}
						prmCandidates = append(prmCandidates, v)
					}
				case "scope":
					scopeFromHeader = strings.TrimSpace(m[2])
				}
			}
		}
	}

	// OpenAI-compatible AI provider gateways often reject POST /v1 and emit RFC 9728
	// WWW-Authenticate challenges on GET /v1/models instead.
	if len(prmCandidates) == 0 && scopeFromHeader == "" {
		modelsProbeURL := strings.TrimSuffix(endpoint, "/") + "/models"
		if validateMCPDiscoveredURL(modelsProbeURL, allowLoopback) == nil {
			if req, reqErr := http.NewRequestWithContext(ctx, http.MethodGet, modelsProbeURL, nil); reqErr == nil {
				req.Header.Set("Accept", "application/json")
				if resp, respErr := client.Do(req); respErr == nil {
					wwwAuth := resp.Header.Get("WWW-Authenticate")
					status := resp.StatusCode
					_ = resp.Body.Close()
					if status == http.StatusUnauthorized && wwwAuth != "" {
						for _, m := range mcpWWWAuthRE.FindAllStringSubmatch(wwwAuth, -1) {
							if len(m) == 3 {
								switch strings.ToLower(m[1]) {
								case "resource_metadata":
									if v := strings.TrimSpace(m[2]); v != "" {
										if err := validateMCPDiscoveredURL(v, allowLoopback); err != nil {
											return discoveredMCPOAuth{}, fmt.Errorf("unsafe OAuth resource_metadata URL: %w", err)
										}
										prmCandidates = append(prmCandidates, v)
									}
								case "scope":
									scopeFromHeader = strings.TrimSpace(m[2])
								}
							}
						}
					}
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
		if err := validateMCPDiscoveredURL(cand, allowLoopback); err != nil {
			return discoveredMCPOAuth{}, fmt.Errorf("unsafe OAuth metadata URL: %w", err)
		}
		if fetchMCPJSON(ctx, client, cand, &prm) == nil && len(prm.AuthorizationServers) > 0 {
			break
		}
	}

	authServers := prm.AuthorizationServers
	if len(authServers) == 0 {
		authServers = []string{origin}
	} else {
		for _, srv := range authServers {
			if err := validateMCPDiscoveredURL(srv, allowLoopback); err != nil {
				return discoveredMCPOAuth{}, fmt.Errorf("unsafe OAuth authorization_servers URL: %w", err)
			}
		}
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
		if err := validateMCPDiscoveredURL(cand, allowLoopback); err != nil {
			return discoveredMCPOAuth{}, fmt.Errorf("unsafe OAuth server metadata URL: %w", err)
		}
		if fetchMCPJSON(ctx, client, cand, &asMeta) == nil && asMeta.AuthorizationEndpoint != "" && asMeta.TokenEndpoint != "" {
			found = true
			break
		}
	}
	if !found {
		return discoveredMCPOAuth{}, fmt.Errorf("OAuth discovery failed for %s — try connecting with a token instead", endpoint)
	}
	if err := validateMCPDiscoveredURL(asMeta.AuthorizationEndpoint, allowLoopback); err != nil {
		return discoveredMCPOAuth{}, fmt.Errorf("unsafe OAuth authorization_endpoint: %w", err)
	}
	if err := validateMCPDiscoveredURL(asMeta.TokenEndpoint, allowLoopback); err != nil {
		return discoveredMCPOAuth{}, fmt.Errorf("unsafe OAuth token_endpoint: %w", err)
	}
	if strings.TrimSpace(asMeta.RegistrationEndpoint) != "" {
		if err := validateMCPDiscoveredURL(asMeta.RegistrationEndpoint, allowLoopback); err != nil {
			return discoveredMCPOAuth{}, fmt.Errorf("unsafe OAuth registration_endpoint: %w", err)
		}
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
		return "", "", fmt.Errorf("client registration failed (HTTP %d): %s", resp.StatusCode, scrubAndClipMCPErrorBody(string(raw)))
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

package voxtcore

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/netip"
	"net/url"
	"regexp"
	"strings"
	"time"
)

const (
	MethodMCPOAuthStart    = "mcp.oauth.start"
	MethodMCPOAuthWait     = "mcp.oauth.wait"
	MethodMCPOAuthExchange = "mcp.oauth.exchange"
	MethodMCPOAuthRefresh  = "mcp.oauth.refresh"
	MethodMCPOAuthCancel   = "mcp.oauth.cancel"
	MethodMCPToolsList     = "mcp.tools.list"
	MethodMCPToolsCall     = "mcp.tools.call"

	mcpProtocolVersion        = "2025-03-26"
	maxMCPResponseBytes       = 2 << 20 // 2 MiB mobile memory ceiling
	defaultMCPTimeout         = 20 * time.Second
	defaultMCPToolCallTimeout = 30 * time.Second
	maxMCPErrorBodyRunes      = 300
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
	return fmt.Sprintf("MCP HTTP %d: %s", e.status, scrubAndClipMCPErrorBody(e.body))
}

var (
	mcpCGNATPrefix     = netip.MustParsePrefix("100.64.0.0/10")
	mcpSecretJSONRE    = regexp.MustCompile(`(?i)"(access_token|refresh_token|client_secret|id_token)"\s*:\s*"[^"]*"`)
	mcpSecretKVRE      = regexp.MustCompile(`(?i)\b(access_token|refresh_token|client_secret|id_token)=([^\s&"',}]+)`)
	mcpSecretBearerRE  = regexp.MustCompile(`(?i)\bBearer\s+[A-Za-z0-9._\-+/=]+`)
	mcpSecretSKTokenRE = regexp.MustCompile(`\bsk-[A-Za-z0-9._\-]{6,}`)
)

func scrubAndClipMCPErrorBody(raw string) string {
	s := strings.TrimSpace(raw)
	if s == "" {
		return ""
	}
	s = mcpSecretJSONRE.ReplaceAllString(s, `"$1":"[redacted]"`)
	s = mcpSecretKVRE.ReplaceAllString(s, `$1=[redacted]`)
	s = mcpSecretBearerRE.ReplaceAllString(s, "Bearer [redacted]")
	s = mcpSecretSKTokenRE.ReplaceAllString(s, "sk-[redacted]")
	return clipUTF8Runes(s, maxMCPErrorBodyRunes)
}

func isLoopbackHost(host string) bool {
	h := strings.ToLower(strings.TrimSuffix(strings.TrimSpace(host), "."))
	if h == "localhost" || h == "127.0.0.1" || h == "::1" || strings.HasSuffix(h, ".localhost") {
		return true
	}
	if addr, err := netip.ParseAddr(h); err == nil {
		return addr.Unmap().IsLoopback()
	}
	return false
}

func isMCPLoopbackEndpoint(raw string) bool {
	u, err := url.Parse(strings.TrimSpace(raw))
	if err != nil || u.Hostname() == "" {
		return false
	}
	return isLoopbackHost(u.Hostname())
}

// validateMCPDiscoveredURL enforces HTTPS and blocks SSRF targets (cloud metadata,
// RFC1918, IPv6 ULA/link-local, non-HTTP(S) schemes) for all OAuth-discovered URLs
// and redirect targets. Plaintext http:// and loopback hosts are permitted ONLY
// when allowLoopback is true (i.e. the user's configured MCP endpoint is loopback).
func validateMCPDiscoveredURL(raw string, allowLoopback bool) error {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return errors.New("MCP URL is required")
	}
	u, err := url.Parse(trimmed)
	if err != nil {
		return fmt.Errorf("invalid MCP URL: %w", err)
	}
	if u.User != nil {
		return errors.New("MCP URL must not embed credentials")
	}
	scheme := strings.ToLower(u.Scheme)
	host := strings.ToLower(strings.TrimSuffix(u.Hostname(), "."))
	if host == "" {
		return errors.New("MCP URL host is required")
	}
	if isLoopbackHost(host) {
		if !allowLoopback {
			return errors.New("discovered MCP URL must not target loopback address")
		}
		if scheme != "http" && scheme != "https" {
			return errors.New("MCP URL must use http:// or https://")
		}
		return nil
	}
	if scheme != "https" {
		return errors.New("remote MCP URL must use https://")
	}
	if host == "metadata.google.internal" || host == "metadata.goog" {
		return errors.New("discovered MCP URL must not target metadata host")
	}
	if addr, err := netip.ParseAddr(host); err == nil {
		addr = addr.Unmap()
		if addr.IsLoopback() ||
			addr.IsPrivate() ||
			addr.IsLinkLocalUnicast() ||
			addr.IsLinkLocalMulticast() ||
			addr.IsMulticast() ||
			addr.IsUnspecified() ||
			mcpCGNATPrefix.Contains(addr) {
			return errors.New("discovered MCP URL must not target private or link-local IP")
		}
	}
	return nil
}

func sameMCPOrigin(a, b *url.URL) bool {
	if a == nil || b == nil {
		return false
	}
	normPort := func(u *url.URL) string {
		if p := u.Port(); p != "" {
			return p
		}
		if strings.EqualFold(u.Scheme, "https") {
			return "443"
		}
		if strings.EqualFold(u.Scheme, "http") {
			return "80"
		}
		return ""
	}
	return strings.EqualFold(a.Scheme, b.Scheme) &&
		strings.EqualFold(a.Hostname(), b.Hostname()) &&
		normPort(a) == normPort(b)
}

func stripMCPSensitiveHeaders(h http.Header) {
	for k := range h {
		switch http.CanonicalHeaderKey(k) {
		case "Accept", "Accept-Encoding", "Accept-Language", "Content-Type", "Content-Length", "User-Agent", "Mcp-Protocol-Version":
			continue
		default:
			h.Del(k)
		}
	}
}

func mcpHTTPClient(base *http.Client, allowLoopback bool) *http.Client {
	transport := sharedHTTPClient.Transport
	var timeout time.Duration
	if base != nil {
		if base.Transport != nil {
			transport = base.Transport
		}
		timeout = base.Timeout
	}
	return &http.Client{
		Transport: transport,
		Timeout:   timeout,
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			if len(via) >= 10 {
				return errors.New("stopped after 10 redirects")
			}
			prev := via[len(via)-1]
			if strings.EqualFold(prev.URL.Scheme, "https") && strings.EqualFold(req.URL.Scheme, "http") {
				return errors.New("refusing HTTPS to HTTP redirect downgrade")
			}
			if err := validateMCPDiscoveredURL(req.URL.String(), allowLoopback); err != nil {
				return fmt.Errorf("unsafe redirect target: %w", err)
			}
			if !sameMCPOrigin(prev.URL, req.URL) {
				stripMCPSensitiveHeaders(req.Header)
			}
			return nil
		},
	}
}

func withDefaultTimeout(ctx context.Context, d time.Duration) (context.Context, context.CancelFunc) {
	if ctx == nil {
		ctx = context.Background()
	}
	if deadline, ok := ctx.Deadline(); ok && time.Until(deadline) <= d {
		return ctx, func() {}
	}
	return context.WithTimeout(ctx, d)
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

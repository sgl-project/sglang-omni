package codexauth

import (
	"context"
	"net/http"
	"net/url"
	"strings"
)

const (
	// DynamicAgentClientID is OpenAI's self-service dynamic registration
	// placeholder used strictly on the first Sign in with ChatGPT request.
	DynamicAgentClientID = "dynamic_agent_client"

	// SIWCScope requests identity, offline refresh, and direct Responses API
	// usage backed by the user's ChatGPT plan.
	SIWCScope = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"

	// SIWCResource is the OAuth target audience for OpenAI's public Responses API.
	SIWCResource = "https://api.openai.com/v1"

	// SIWCAPIBaseURL is the public OpenAI API root for SIWC plan-backed tokens.
	SIWCAPIBaseURL = "https://api.openai.com/v1"

	// ModeSIWC identifies official OpenAI Sign in with ChatGPT credentials.
	ModeSIWC = "siwc"
)

// OpenAISIWC is an alias for OpenAI (official SIWC endpoints).
var OpenAISIWC = OpenAI

func isValidSIWCStored(s stored) bool {
	cid := strings.TrimSpace(s.ClientID)
	return s.Mode == ModeSIWC && cid != "" && cid != DynamicAgentClientID
}

// IsSIWC reports whether item is a stored Sign in with ChatGPT credential.
func IsSIWC(item string) bool {
	s, ok := decode(item)
	return ok && isValidSIWCStored(s)
}

// Mode returns the stored credential mode ("siwc" or "").
func Mode(item string) string {
	s, ok := decode(item)
	if !ok {
		return ""
	}
	return s.Mode
}

// IssuedClientID returns the dynamically issued OpenAI client_id stored in item.
func IssuedClientID(item string) string {
	s, ok := decode(item)
	if !ok {
		return ""
	}
	return s.ClientID
}

// HostID returns the persistent ext_agent_host_id stored in item.
func HostID(item string) string {
	s, ok := decode(item)
	if !ok {
		return ""
	}
	return s.HostID
}

// TokenEndpoint returns the stored token endpoint for item, or "".
func TokenEndpoint(item string) string {
	s, ok := decode(item)
	if !ok {
		return ""
	}
	return s.TokenURL
}

func credentialFor(st stored, access string) Credential {
	return Credential{
		Access:    access,
		AccountID: st.AccountID,
		Mode:      ModeSIWC,
		BaseURL:   SIWCAPIBaseURL,
	}
}

// AuthorizeSIWCURL builds the official OpenAI Sign in with ChatGPT PKCE URL.
// When existingClientID is empty, it requests dynamic registration using
// client_id=dynamic_agent_client and agent_name_hint. On re-authorization it
// reuses existingClientID and omits agent_name_hint.
func (s *Session) AuthorizeSIWCURL(redirect, state, challenge, nonce, existingClientID string, promptLogin bool) string {
	endpoint := strings.TrimSpace(s.cfg.Endpoints.Authorize)
	if endpoint == "" {
		endpoint = OpenAISIWC.Authorize
	}
	cid := strings.TrimSpace(existingClientID)
	isInitial := cid == "" || cid == DynamicAgentClientID
	if isInitial {
		cid = DynamicAgentClientID
	}

	q := url.Values{
		"response_type":         {"code"},
		"client_id":             {cid},
		"redirect_uri":          {redirect},
		"scope":                 {SIWCScope},
		"resource":              {SIWCResource},
		"state":                 {state},
		"code_challenge":        {challenge},
		"code_challenge_method": {"S256"},
	}
	if nonce != "" {
		q.Set("nonce", nonce)
	}
	if hostID := strings.TrimSpace(s.cfg.HostID); hostID != "" {
		q.Set("ext_agent_host_id", hostID)
	}
	if isInitial {
		appName := strings.TrimSpace(s.cfg.AppName)
		if appName == "" {
			appName = "Voxt"
		}
		q.Set("agent_name_hint", appName)
	}
	if promptLogin {
		q.Set("prompt", "login")
	}
	return endpoint + "?" + q.Encode()
}

// ExchangeCodeWithClient exchanges an authorization code using an issued
// dynamic client_id (e.g. "oaiapp_...") under the official SIWC flow and saves
// the metadata needed for subsequent refreshes and re-authorization.
func (s *Session) ExchangeCodeWithClient(ctx context.Context, code, redirect, verifier, issuedClientID string) (string, error) {
	t, cid, err := s.postSIWCExchange(ctx, code, redirect, verifier, issuedClientID)
	if err != nil {
		return "", err
	}
	return s.finishLoginWith(s.siwcStored(cid), t)
}

func (s *Session) siwcStored(issuedClientID string) stored {
	tokenURL := strings.TrimSpace(s.cfg.Endpoints.Token)
	if tokenURL == "" {
		tokenURL = OpenAISIWC.Token
	}
	return stored{
		Version:  2,
		Mode:     ModeSIWC,
		ClientID: strings.TrimSpace(issuedClientID),
		HostID:   strings.TrimSpace(s.cfg.HostID),
		Resource: SIWCResource,
		TokenURL: tokenURL,
	}
}

func (cb *callback) baseStored(issuedClientID string) stored {
	if cb.s.cfg.Mode == ModeSIWC {
		return cb.s.siwcStored(issuedClientID)
	}
	return stored{}
}

func (s *Session) postSIWCExchange(ctx context.Context, code, redirect, verifier, issuedClientID string) (tokens, string, error) {
	cid := strings.TrimSpace(issuedClientID)
	if cid == "" || cid == DynamicAgentClientID {
		return tokens{}, "", &Error{Kind: KindExchange, Code: "missing_client_id"}
	}
	tokenURL := strings.TrimSpace(s.cfg.Endpoints.Token)
	if tokenURL == "" {
		tokenURL = OpenAISIWC.Token
	}
	form := url.Values{
		"grant_type":    {"authorization_code"},
		"code":          {code},
		"redirect_uri":  {redirect},
		"client_id":     {cid},
		"code_verifier": {verifier},
		"resource":      {SIWCResource},
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, tokenURL, strings.NewReader(form.Encode()))
	if err != nil {
		return tokens{}, "", &Error{Kind: KindExchange, Err: err}
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	req.Header.Set("Accept", "application/json")
	t, status, oc, err := s.postToken(req)
	switch {
	case err != nil:
		return tokens{}, "", &Error{Kind: KindNetwork, Err: err}
	case status/100 != 2:
		return tokens{}, "", &Error{Kind: KindExchange, Status: status, Code: oc}
	}
	return t, cid, nil
}

func (s *Session) postRefreshFor(ctx context.Context, st stored) (tokens, error) {
	if !isValidSIWCStored(st) {
		return tokens{}, &Error{Kind: KindSignedOut, Code: "missing_client_id"}
	}
	cid := strings.TrimSpace(st.ClientID)
	tokenURL := strings.TrimSpace(st.TokenURL)
	if tokenURL == "" {
		tokenURL = strings.TrimSpace(s.cfg.Endpoints.Token)
	}
	if tokenURL == "" {
		tokenURL = OpenAI.Token
	}
	resource := strings.TrimSpace(st.Resource)
	if resource == "" {
		resource = SIWCResource
	}
	form := url.Values{
		"grant_type":    {"refresh_token"},
		"client_id":     {cid},
		"refresh_token": {st.Refresh},
		"resource":      {resource},
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, tokenURL, strings.NewReader(form.Encode()))
	if err != nil {
		return tokens{}, &Error{Kind: KindNetwork, Err: err}
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	req.Header.Set("Accept", "application/json")
	t, status, oc, err := s.postToken(req)
	switch {
	case err != nil:
		return tokens{}, &Error{Kind: KindNetwork, Err: err}
	case status == 400 || status == 401:
		return tokens{}, &Error{Kind: KindSignedOut, Status: status, Code: oc}
	case status/100 != 2 || t.Access == "":
		return tokens{}, &Error{Kind: KindNetwork, Status: status, Code: oc}
	}
	return t, nil
}

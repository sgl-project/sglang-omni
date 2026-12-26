package voxtcore

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/oauthpkce"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providerauth"
)

const (
	MethodProviderAuthStart    = "auth.provider.start"
	MethodProviderAuthWait     = "auth.provider.wait"
	MethodProviderAuthExchange = "auth.provider.exchange"
	MethodProviderAuthCancel   = "auth.provider.cancel"
)

// ProviderAuthStartRequest begins a generic provider PKCE sign-in flow.
// Supported providers: "openrouter", "codex" / "openai".
type ProviderAuthStartRequest struct {
	Provider         string `json:"provider"`
	PromptLogin      bool   `json:"promptLogin,omitempty"`
	HostID           string `json:"hostID,omitempty"`
	ExistingClientID string `json:"existingClientID,omitempty"`
	AppName          string `json:"appName,omitempty"`
}

// ProviderAuthStartResult returns the authorization URL and session handle.
type ProviderAuthStartResult struct {
	SessionID    string `json:"sessionID"`
	Provider     string `json:"provider"`
	AuthorizeURL string `json:"authorizeURL"`
	RedirectURI  string `json:"redirectURI"`
	State        string `json:"state"`
	Verifier     string `json:"verifier"`
	HostID       string `json:"hostID,omitempty"`
	Mode         string `json:"mode,omitempty"`
}

type ProviderAuthWaitRequest struct {
	SessionID string `json:"sessionID"`
}

type ProviderAuthExchangeRequest struct {
	SessionID   string `json:"sessionID,omitempty"`
	Provider    string `json:"provider,omitempty"`
	Input       string `json:"input"`
	RedirectURI string `json:"redirectURI,omitempty"`
	State       string `json:"state,omitempty"`
	Verifier    string `json:"verifier,omitempty"`
	HostID      string `json:"hostID,omitempty"`
	Mode        string `json:"mode,omitempty"`
}

type ProviderAuthCancelRequest struct {
	SessionID string `json:"sessionID,omitempty"`
}

// ProviderAuthResult is the unified output of a completed provider sign-in.
type ProviderAuthResult struct {
	Provider       string `json:"provider"`
	CredentialKind string `json:"credentialKind"`
	Secret         string `json:"secret"`
	UserID         string `json:"userID,omitempty"`
	Email          string `json:"email,omitempty"`
	AccountID      string `json:"accountID,omitempty"`
	Mode           string `json:"mode,omitempty"`
	ClientID       string `json:"clientID,omitempty"`
	HostID         string `json:"hostID,omitempty"`
}

type pendingProviderAuth struct {
	id       string
	provider string
	redirect string
	state    string
	verifier string
	loopback *oauthpkce.LoopbackServer
}

var (
	providerAuthMu              sync.Mutex
	pendingProviderAuths        = map[string]*pendingProviderAuth{}
	openRouterEndpointsOverride *providerauth.OpenRouterEndpoints
)

func activeOpenRouterEndpoints() providerauth.OpenRouterEndpoints {
	if openRouterEndpointsOverride != nil {
		return *openRouterEndpointsOverride
	}
	return providerauth.OpenRouter
}

func providerAuthStart(req ProviderAuthStartRequest, client *http.Client) (ProviderAuthStartResult, error) {
	provider := strings.ToLower(strings.TrimSpace(req.Provider))
	switch provider {
	case "codex", "openai":
		started, err := codexAuthStart(CodexAuthStartRequest{
			PromptLogin:      req.PromptLogin,
			HostID:           req.HostID,
			ExistingClientID: req.ExistingClientID,
			AppName:          req.AppName,
		}, client)
		if err != nil {
			return ProviderAuthStartResult{}, err
		}
		return ProviderAuthStartResult{
			SessionID:    started.SessionID,
			Provider:     "codex",
			AuthorizeURL: started.AuthorizeURL,
			RedirectURI:  started.RedirectURI,
			State:        started.State,
			Verifier:     started.Verifier,
			HostID:       started.HostID,
			Mode:         started.Mode,
		}, nil
	case "openrouter":
		return openRouterAuthStart()
	default:
		return ProviderAuthStartResult{}, &Error{Code: CodeParams, Message: "unsupported auth provider"}
	}
}

func openRouterAuthStart() (ProviderAuthStartResult, error) {
	ch, err := oauthpkce.NewChallenge()
	if err != nil {
		return ProviderAuthStartResult{}, err
	}
	idBytes := make([]byte, 8)
	if _, err := rand.Read(idBytes); err != nil {
		return ProviderAuthStartResult{}, err
	}
	sessionID := "or-" + hex.EncodeToString(idBytes)

	loopback, err := oauthpkce.StartLoopback(oauthpkce.LoopbackOptions{
		Path:           "/auth/callback",
		ExpectedState:  ch.State,
		StateInPath:    true,
		SuccessMessage: "Connected OpenRouter to Voxt. Returning to the app…",
		FailureMessage: "OpenRouter sign-in failed. Please try again.",
	})
	if err != nil {
		return ProviderAuthStartResult{}, err
	}

	authURL := providerauth.OpenRouterAuthorizeURL(activeOpenRouterEndpoints(), loopback.RedirectURI, ch.State, ch.Challenge)
	pending := &pendingProviderAuth{
		id:       sessionID,
		provider: "openrouter",
		redirect: loopback.RedirectURI,
		state:    ch.State,
		verifier: ch.Verifier,
		loopback: loopback,
	}

	providerAuthMu.Lock()
	for k, old := range pendingProviderAuths {
		old.loopback.Close()
		delete(pendingProviderAuths, k)
	}
	pendingProviderAuths[sessionID] = pending
	providerAuthMu.Unlock()

	return ProviderAuthStartResult{
		SessionID:    sessionID,
		Provider:     "openrouter",
		AuthorizeURL: authURL,
		RedirectURI:  loopback.RedirectURI,
		State:        ch.State,
		Verifier:     ch.Verifier,
	}, nil
}

func providerAuthWait(ctx context.Context, req ProviderAuthWaitRequest, client *http.Client) (ProviderAuthResult, error) {
	if strings.HasPrefix(req.SessionID, "codex-") {
		res, err := codexAuthWait(ctx, CodexAuthWaitRequest{SessionID: req.SessionID}, client)
		if err != nil {
			return ProviderAuthResult{}, err
		}
		return ProviderAuthResult{
			Provider:       "codex",
			CredentialKind: providerauth.CredentialKindOAuthSession,
			Secret:         res.Item,
			Email:          res.Email,
			AccountID:      res.AccountID,
			Mode:           res.Mode,
			ClientID:       res.ClientID,
			HostID:         res.HostID,
		}, nil
	}

	providerAuthMu.Lock()
	pending := pendingProviderAuths[req.SessionID]
	providerAuthMu.Unlock()
	if pending == nil {
		return ProviderAuthResult{}, &Error{Code: CodeParams, Message: "unknown or expired sign-in session"}
	}
	defer func() {
		pending.loopback.Close()
		providerAuthMu.Lock()
		delete(pendingProviderAuths, req.SessionID)
		providerAuthMu.Unlock()
	}()

	waitCtx, cancel := context.WithTimeout(ctx, 5*time.Minute)
	defer cancel()

	cb, err := pending.loopback.Wait(waitCtx)
	if err != nil {
		return ProviderAuthResult{}, err
	}
	return exchangeOpenRouter(ctx, cb.Code, pending.verifier, client)
}

func providerAuthExchange(ctx context.Context, req ProviderAuthExchangeRequest, client *http.Client) (ProviderAuthResult, error) {
	provider := strings.ToLower(strings.TrimSpace(req.Provider))
	if provider == "codex" || provider == "openai" || strings.HasPrefix(req.SessionID, "codex-") {
		res, err := codexAuthExchange(ctx, CodexAuthExchangeRequest{
			SessionID:   req.SessionID,
			Input:       req.Input,
			RedirectURI: req.RedirectURI,
			State:       req.State,
			Verifier:    req.Verifier,
			HostID:      req.HostID,
			Mode:        req.Mode,
		}, client)
		if err != nil {
			return ProviderAuthResult{}, err
		}
		return ProviderAuthResult{
			Provider:       "codex",
			CredentialKind: providerauth.CredentialKindOAuthSession,
			Secret:         res.Item,
			Email:          res.Email,
			AccountID:      res.AccountID,
			Mode:           res.Mode,
			ClientID:       res.ClientID,
			HostID:         res.HostID,
		}, nil
	}

	verifier := strings.TrimSpace(req.Verifier)
	expectedState := strings.TrimSpace(req.State)
	if req.SessionID != "" {
		providerAuthMu.Lock()
		pending := pendingProviderAuths[req.SessionID]
		if pending != nil {
			delete(pendingProviderAuths, req.SessionID)
		}
		providerAuthMu.Unlock()
		if pending != nil {
			pending.loopback.Close()
			if verifier == "" {
				verifier = pending.verifier
			}
			if expectedState == "" {
				expectedState = pending.state
			}
		}
	}
	if provider != "" && provider != "openrouter" {
		return ProviderAuthResult{}, &Error{Code: CodeParams, Message: "unsupported auth provider"}
	}
	cb, err := oauthpkce.ParseCallbackInput(req.Input, expectedState)
	if err != nil {
		return ProviderAuthResult{}, &Error{Code: CodeParams, Message: err.Error()}
	}
	if verifier == "" {
		return ProviderAuthResult{}, &Error{Code: CodeParams, Message: "missing PKCE verifier"}
	}
	return exchangeOpenRouter(ctx, cb.Code, verifier, client)
}

func exchangeOpenRouter(ctx context.Context, code, verifier string, client *http.Client) (ProviderAuthResult, error) {
	res, err := providerauth.ExchangeOpenRouterCode(ctx, client, activeOpenRouterEndpoints(), code, verifier)
	if err != nil {
		return ProviderAuthResult{}, &Error{Code: CodeConfig, Field: FieldSignIn, Message: err.Error()}
	}
	return ProviderAuthResult{
		Provider:       "openrouter",
		CredentialKind: providerauth.CredentialKindAPIKey,
		Secret:         res.Key,
		UserID:         res.UserID,
	}, nil
}

func providerAuthCancel(req ProviderAuthCancelRequest) {
	if strings.HasPrefix(req.SessionID, "codex-") {
		codexAuthCancel(CodexAuthCancelRequest{SessionID: req.SessionID})
		return
	}
	var toClose []*pendingProviderAuth
	providerAuthMu.Lock()
	if req.SessionID == "" {
		for k, p := range pendingProviderAuths {
			toClose = append(toClose, p)
			delete(pendingProviderAuths, k)
		}
	} else if p := pendingProviderAuths[req.SessionID]; p != nil {
		toClose = append(toClose, p)
		delete(pendingProviderAuths, req.SessionID)
	}
	providerAuthMu.Unlock()
	for _, p := range toClose {
		if p.loopback != nil {
			p.loopback.Close()
		}
	}
	if req.SessionID == "" {
		codexAuthCancel(CodexAuthCancelRequest{})
	}
}

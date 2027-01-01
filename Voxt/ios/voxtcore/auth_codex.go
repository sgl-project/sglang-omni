package voxtcore

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"html"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/codexauth"
	"github.com/sgl-project/sglang-omni/Voxt/internal/oauthpkce"
)

const (
	MethodCodexAuthStart    = "auth.codex.start"
	MethodCodexAuthWait     = "auth.codex.wait"
	MethodCodexAuthExchange = "auth.codex.exchange"
	MethodCodexAuthCancel   = "auth.codex.cancel"
	MethodCodexAuthStatus   = "auth.codex.status"
)

// codexMemStore bridges iOS Keychain items with codexauth.Session's Store
// interface and tracks refresh-token rotation so iOS can persist updates.
type codexMemStore struct {
	mu   sync.Mutex
	item string
	seen map[string]struct{}
}

func newCodexMemStore(item string) *codexMemStore {
	s := &codexMemStore{item: item}
	if item != "" {
		s.seen = map[string]struct{}{item: {}}
	}
	return s
}

func (m *codexMemStore) Get() (string, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.item, nil
}

func (m *codexMemStore) Set(value string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.item = value
	if value != "" {
		if m.seen == nil {
			m.seen = map[string]struct{}{}
		}
		m.seen[value] = struct{}{}
	}
	return nil
}

func (m *codexMemStore) hasSeen(item string) bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.item == "" || item == "" {
		return false
	}
	if m.item == item {
		return true
	}
	_, ok := m.seen[item]
	return ok
}

func (m *codexMemStore) rotatedFrom(original string) string {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.item != "" && m.item != original {
		return m.item
	}
	return ""
}

// Process-wide per-account cached codexauth.Sessions so multiple signed-in
// ChatGPT accounts reuse their in-memory access tokens independently without
// evicting each other.
type codexCacheEntry struct {
	client  *http.Client
	store   *codexMemStore
	session *codexauth.Session
}

var codexCache struct {
	mu       sync.Mutex
	sessions map[string]*codexCacheEntry
}

func codexCacheKey(item string) string {
	acct := strings.TrimSpace(codexauth.AccountID(item))
	email := strings.ToLower(strings.TrimSpace(codexauth.Email(item)))
	if acct != "" || email != "" {
		return acct + "|" + email
	}
	sum := sha256.Sum256([]byte(item))
	return hex.EncodeToString(sum[:8])
}

func sharedCodexSession(item string, client *http.Client) (*codexauth.Session, *codexMemStore) {
	key := codexCacheKey(item)
	codexCache.mu.Lock()
	defer codexCache.mu.Unlock()
	if codexCache.sessions == nil {
		codexCache.sessions = map[string]*codexCacheEntry{}
	}
	if entry, ok := codexCache.sessions[key]; ok && entry.session != nil && entry.store != nil && entry.client == client {
		if entry.store.hasSeen(item) {
			return entry.session, entry.store
		}
	}
	store := newCodexMemStore(item)
	sess := codexauth.NewSession(codexauth.Config{
		Store:     store,
		Endpoints: activeCodexEndpointsForItem(item),
		HostID:    codexauth.HostID(item),
		ClientID:  codexauth.IssuedClientID(item),
		Mode:      codexauth.Mode(item),
		HTTP:      func() *http.Client { return client },
	})
	codexCache.sessions[key] = &codexCacheEntry{
		client:  client,
		store:   store,
		session: sess,
	}
	return sess, store
}

type CodexAuthStartRequest struct {
	PromptLogin      bool   `json:"promptLogin,omitempty"`
	HostID           string `json:"hostID,omitempty"`
	ExistingClientID string `json:"existingClientID,omitempty"`
	AppName          string `json:"appName,omitempty"`
}

type CodexAuthStartResult struct {
	SessionID    string `json:"sessionID"`
	AuthorizeURL string `json:"authorizeURL"`
	RedirectURI  string `json:"redirectURI"`
	State        string `json:"state"`
	Verifier     string `json:"verifier"`
	HostID       string `json:"hostID,omitempty"`
	Mode         string `json:"mode,omitempty"`
}

type CodexAuthWaitRequest struct {
	SessionID string `json:"sessionID"`
}

type CodexAuthExchangeRequest struct {
	SessionID   string `json:"sessionID,omitempty"`
	Input       string `json:"input"`
	RedirectURI string `json:"redirectURI,omitempty"`
	State       string `json:"state,omitempty"`
	Verifier    string `json:"verifier,omitempty"`
	HostID      string `json:"hostID,omitempty"`
	Mode        string `json:"mode,omitempty"`
}

type CodexAuthCancelRequest struct {
	SessionID string `json:"sessionID"`
}

type CodexAuthStatusRequest struct {
	Item string `json:"item"`
}

type CodexAuthResult struct {
	Item      string `json:"item"`
	Email     string `json:"email,omitempty"`
	AccountID string `json:"accountID,omitempty"`
	Mode      string `json:"mode,omitempty"`
	ClientID  string `json:"clientID,omitempty"`
	HostID    string `json:"hostID,omitempty"`
}

type CodexAuthStatusResult struct {
	SignedIn  bool   `json:"signedIn"`
	Email     string `json:"email,omitempty"`
	AccountID string `json:"accountID,omitempty"`
	Mode      string `json:"mode,omitempty"`
	ClientID  string `json:"clientID,omitempty"`
	HostID    string `json:"hostID,omitempty"`
}

type pendingCodexLogin struct {
	id               string
	redirect         string
	state            string
	verifier         string
	hostID           string
	mode             string
	existingClientID string
	loopback         *oauthpkce.LoopbackServer
	closeFn          func()
}

type codexCallbackResult struct {
	code string
	err  error
}

func deliverCodex(ch chan codexCallbackResult, res codexCallbackResult) {
	select {
	case ch <- res:
	default:
	}
}

var codexLoginMu sync.Mutex
var pendingCodexLogins = map[string]*pendingCodexLogin{}

var codexEndpointsOverride *codexauth.Endpoints

func activeCodexEndpoints() codexauth.Endpoints {
	if codexEndpointsOverride != nil {
		return *codexEndpointsOverride
	}
	return codexauth.OpenAI
}

func activeCodexEndpointsForItem(item string) codexauth.Endpoints {
	return activeCodexEndpoints()
}

func codexAuthStart(req CodexAuthStartRequest, client *http.Client) (CodexAuthStartResult, error) {
	ch, err := oauthpkce.NewChallenge()
	if err != nil {
		return CodexAuthStartResult{}, err
	}
	idBytes := make([]byte, 8)
	if _, err := rand.Read(idBytes); err != nil {
		return CodexAuthStartResult{}, err
	}
	sessionID := "codex-" + hex.EncodeToString(idBytes)

	hostID := strings.TrimSpace(req.HostID)
	if hostID == "" {
		hostID, err = oauthpkce.NewHostID()
		if err != nil {
			return CodexAuthStartResult{}, err
		}
	}
	appName := strings.TrimSpace(req.AppName)
	if appName == "" {
		appName = "Voxt"
	}

	// OpenAI SIWC accepts loopback 127.0.0.1 on any port. Prefer 1455/1457 for
	// familiarity, falling back to an ephemeral port automatically.
	loopback, err := oauthpkce.StartLoopback(oauthpkce.LoopbackOptions{
		Ports:          []int{1455, 1457},
		Path:           "/auth/callback",
		ExpectedState:  ch.State,
		SuccessMessage: "Signed in to Voxt. Returning to the app…",
		FailureMessage: "Invalid sign-in state. Please try again.",
	})
	redirect := "http://127.0.0.1:1455/auth/callback"
	closeFn := func() {}
	if err == nil && loopback != nil {
		redirect = loopback.RedirectURI
		closeFn = loopback.Close
	}

	tmpSess := codexauth.NewSession(codexauth.Config{
		Store:     &codexMemStore{},
		Endpoints: activeCodexEndpoints(),
		Mode:      codexauth.ModeSIWC,
		AppName:   appName,
		HostID:    hostID,
		ClientID:  strings.TrimSpace(req.ExistingClientID),
		HTTP:      func() *http.Client { return client },
	})
	authURL := tmpSess.AuthorizeSIWCURL(redirect, ch.State, ch.Challenge, ch.Nonce, req.ExistingClientID, req.PromptLogin)

	pending := &pendingCodexLogin{
		id:               sessionID,
		redirect:         redirect,
		state:            ch.State,
		verifier:         ch.Verifier,
		hostID:           hostID,
		mode:             codexauth.ModeSIWC,
		existingClientID: strings.TrimSpace(req.ExistingClientID),
		loopback:         loopback,
		closeFn:          closeFn,
	}

	codexLoginMu.Lock()
	for k, old := range pendingCodexLogins {
		old.closeFn()
		delete(pendingCodexLogins, k)
	}
	pendingCodexLogins[sessionID] = pending
	codexLoginMu.Unlock()

	return CodexAuthStartResult{
		SessionID:    sessionID,
		AuthorizeURL: authURL,
		RedirectURI:  redirect,
		State:        ch.State,
		Verifier:     ch.Verifier,
		HostID:       hostID,
		Mode:         codexauth.ModeSIWC,
	}, nil
}

func codexAuthWait(ctx context.Context, req CodexAuthWaitRequest, client *http.Client) (CodexAuthResult, error) {
	codexLoginMu.Lock()
	pending := pendingCodexLogins[req.SessionID]
	codexLoginMu.Unlock()
	if pending == nil || pending.loopback == nil {
		return CodexAuthResult{}, &Error{Code: CodeParams, Message: "unknown or expired sign-in session"}
	}
	defer func() {
		pending.closeFn()
		codexLoginMu.Lock()
		delete(pendingCodexLogins, req.SessionID)
		codexLoginMu.Unlock()
	}()

	waitCtx, cancel := context.WithTimeout(ctx, 5*time.Minute)
	defer cancel()

	cb, err := pending.loopback.Wait(waitCtx)
	if err != nil {
		return CodexAuthResult{}, err
	}
	cid := strings.TrimSpace(cb.ClientID)
	if cid == "" {
		cid = pending.existingClientID
	}
	return exchangeCodexCode(ctx, cb.Code, pending.redirect, pending.verifier, cid, pending.hostID, pending.mode, client)
}

func codexAuthExchange(ctx context.Context, req CodexAuthExchangeRequest, client *http.Client) (CodexAuthResult, error) {
	redirect := strings.TrimSpace(req.RedirectURI)
	verifier := strings.TrimSpace(req.Verifier)
	expectedState := strings.TrimSpace(req.State)
	hostID := strings.TrimSpace(req.HostID)
	mode := strings.TrimSpace(req.Mode)
	existingCID := ""

	if req.SessionID != "" {
		codexLoginMu.Lock()
		pending := pendingCodexLogins[req.SessionID]
		if pending != nil {
			delete(pendingCodexLogins, req.SessionID)
		}
		codexLoginMu.Unlock()
		if pending != nil {
			pending.closeFn()
			if redirect == "" {
				redirect = pending.redirect
			}
			if verifier == "" {
				verifier = pending.verifier
			}
			if expectedState == "" {
				expectedState = pending.state
			}
			if hostID == "" {
				hostID = pending.hostID
			}
			if mode == "" {
				mode = pending.mode
			}
			existingCID = pending.existingClientID
		}
	}

	cb, err := oauthpkce.ParseCallbackInput(req.Input, expectedState)
	if err != nil {
		return CodexAuthResult{}, &Error{Code: CodeParams, Message: err.Error()}
	}
	if redirect == "" || verifier == "" {
		return CodexAuthResult{}, &Error{Code: CodeParams, Message: "missing PKCE verifier or redirect URI"}
	}
	cid := strings.TrimSpace(cb.ClientID)
	if cid == "" {
		cid = existingCID
	}
	return exchangeCodexCode(ctx, cb.Code, redirect, verifier, cid, hostID, mode, client)
}

func exchangeCodexCode(ctx context.Context, code, redirect, verifier, issuedClientID, hostID, mode string, client *http.Client) (CodexAuthResult, error) {
	store := newCodexMemStore("")
	sess := codexauth.NewSession(codexauth.Config{
		Store:     store,
		Endpoints: activeCodexEndpoints(),
		Mode:      codexauth.ModeSIWC,
		HostID:    hostID,
		ClientID:  issuedClientID,
		HTTP:      func() *http.Client { return client },
	})
	email, err := sess.ExchangeCodeWithClient(ctx, code, redirect, verifier, issuedClientID)
	if err != nil {
		return CodexAuthResult{}, &Error{Code: CodeConfig, Field: FieldSignIn, Message: err.Error()}
	}
	item, _ := store.Get()
	if item == "" {
		return CodexAuthResult{}, &Error{Code: CodeInternal, Message: "sign-in completed without session item"}
	}
	key := codexCacheKey(item)
	codexCache.mu.Lock()
	if codexCache.sessions == nil {
		codexCache.sessions = map[string]*codexCacheEntry{}
	}
	codexCache.sessions[key] = &codexCacheEntry{
		client:  client,
		store:   store,
		session: sess,
	}
	codexCache.mu.Unlock()
	return CodexAuthResult{
		Item:      item,
		Email:     email,
		AccountID: codexauth.AccountID(item),
		Mode:      codexauth.Mode(item),
		ClientID:  codexauth.IssuedClientID(item),
		HostID:    codexauth.HostID(item),
	}, nil
}

func codexAuthCancel(req CodexAuthCancelRequest) {
	var toClose []*pendingCodexLogin
	codexLoginMu.Lock()
	if req.SessionID == "" {
		for k, p := range pendingCodexLogins {
			toClose = append(toClose, p)
			delete(pendingCodexLogins, k)
		}
	} else if p := pendingCodexLogins[req.SessionID]; p != nil {
		toClose = append(toClose, p)
		delete(pendingCodexLogins, req.SessionID)
	}
	codexLoginMu.Unlock()
	for _, p := range toClose {
		if p.closeFn != nil {
			p.closeFn()
		}
	}
}

func codexAuthStatus(req CodexAuthStatusRequest) CodexAuthStatusResult {
	item := strings.TrimSpace(req.Item)
	if item == "" {
		return CodexAuthStatusResult{SignedIn: false}
	}
	return CodexAuthStatusResult{
		SignedIn:  codexauth.IsSIWC(item),
		Email:     codexauth.Email(item),
		AccountID: codexauth.AccountID(item),
		Mode:      codexauth.Mode(item),
		ClientID:  codexauth.IssuedClientID(item),
		HostID:    codexauth.HostID(item),
	}
}

func writeLoopbackPage(w http.ResponseWriter, status int, msg string) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.WriteHeader(status)
	fmt.Fprintf(w, `<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Voxt</title><style>body{font-family:-apple-system,BlinkMacSystemFont,sans-serif;display:flex;align-items:center;justify-content:center;min-height:100vh;margin:0;background:#f5f5f7;color:#111}p{font-size:16px;font-weight:500;padding:0 24px;text-align:center}@media(prefers-color-scheme:dark){body{background:#141416;color:#f2f2f4}}</style></head><body><p>%s</p></body></html>`, html.EscapeString(msg))
}

func parseOAuthCallbackInput(raw, expectedState string) (string, string, error) {
	cb, err := oauthpkce.ParseCallbackInput(raw, expectedState)
	if err != nil {
		return "", "", err
	}
	return cb.Code, cb.State, nil
}

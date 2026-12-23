package oauthpkce

import (
	"context"
	"crypto/subtle"
	"errors"
	"fmt"
	"html"
	"net"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

// LoopbackOptions configures an RFC 8252 loopback HTTP callback listener.
type LoopbackOptions struct {
	// Ports lists preferred loopback ports tried in order before falling back
	// to an ephemeral port (0). Leave empty to bind an ephemeral port directly.
	Ports []int
	// UseLocalhostHostname formats RedirectURI with "localhost" instead of "127.0.0.1".
	UseLocalhostHostname bool
	// Path is the callback path (defaults to "/auth/callback").
	Path string
	// ExpectedState is verified in constant time (in query param "state", or
	// as the trailing path segment when StateInPath is true).
	ExpectedState string
	// StateInPath appends "/<ExpectedState>" to Path for providers that do not
	// echo a top-level state query parameter.
	StateInPath    bool
	SuccessMessage string
	FailureMessage string
}

// LoopbackServer receives one OAuth authorization callback on 127.0.0.1.
type LoopbackServer struct {
	RedirectURI string
	Port        int

	srv      *http.Server
	resultCh chan callbackDelivery
	closed   chan struct{}
	claimed  atomic.Bool
	once     sync.Once
}

type callbackDelivery struct {
	res CallbackResult
	err error
}

// StartLoopback binds a loopback HTTP listener on 127.0.0.1 and begins serving
// callbacks immediately. Always call Close when finished.
func StartLoopback(opts LoopbackOptions) (*LoopbackServer, error) {
	basePath := strings.TrimSpace(opts.Path)
	if basePath == "" {
		basePath = "/auth/callback"
	}
	if !strings.HasPrefix(basePath, "/") {
		basePath = "/" + basePath
	}
	basePath = strings.TrimRight(basePath, "/")
	if basePath == "" {
		basePath = "/auth/callback"
	}

	callbackPath := basePath
	if opts.StateInPath && opts.ExpectedState != "" {
		callbackPath = basePath + "/" + opts.ExpectedState
	}

	var ln net.Listener
	var port int
	var lastErr error
	for _, candidate := range opts.Ports {
		l, err := net.Listen("tcp4", fmt.Sprintf("127.0.0.1:%d", candidate))
		if err == nil {
			ln = l
			port = l.Addr().(*net.TCPAddr).Port
			break
		}
		lastErr = err
		if !errors.Is(err, syscall.EADDRINUSE) {
			break
		}
	}
	if ln == nil {
		l, err := net.Listen("tcp4", "127.0.0.1:0")
		if err != nil {
			if lastErr != nil {
				return nil, lastErr
			}
			return nil, err
		}
		ln = l
		port = l.Addr().(*net.TCPAddr).Port
	}

	host := "127.0.0.1"
	if opts.UseLocalhostHostname {
		host = "localhost"
	}
	successMsg := opts.SuccessMessage
	if successMsg == "" {
		successMsg = "Signed in to Voxt. Returning to the app…"
	}
	failureMsg := opts.FailureMessage
	if failureMsg == "" {
		failureMsg = "Sign-in failed. Please try again."
	}

	ls := &LoopbackServer{
		RedirectURI: fmt.Sprintf("http://%s:%d%s", host, port, callbackPath),
		Port:        port,
		resultCh:    make(chan callbackDelivery, 1),
		closed:      make(chan struct{}),
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if opts.StateInPath {
			if subtle.ConstantTimeCompare([]byte(r.URL.Path), []byte(callbackPath)) != 1 {
				http.NotFound(w, r)
				return
			}
		} else if r.URL.Path != callbackPath {
			http.NotFound(w, r)
			return
		}

		q := r.URL.Query()
		gotState := strings.TrimSpace(q.Get("state"))
		if !opts.StateInPath && opts.ExpectedState != "" {
			if subtle.ConstantTimeCompare([]byte(gotState), []byte(opts.ExpectedState)) != 1 {
				writePage(w, http.StatusBadRequest, "Invalid sign-in state. Please try again.")
				return
			}
		} else if opts.StateInPath && opts.ExpectedState != "" {
			gotState = opts.ExpectedState
		}

		if !ls.claimed.CompareAndSwap(false, true) {
			writePage(w, http.StatusBadRequest, failureMsg)
			return
		}

		res := CallbackResult{
			Code:             strings.TrimSpace(q.Get("code")),
			State:            gotState,
			ClientID:         strings.TrimSpace(q.Get("client_id")),
			Scope:            strings.TrimSpace(q.Get("scope")),
			Error:            strings.TrimSpace(q.Get("error")),
			ErrorDescription: strings.TrimSpace(q.Get("error_description")),
		}

		if res.Error != "" {
			ls.deliver(callbackDelivery{res: res, err: fmt.Errorf("sign-in declined: %s", res.Error)})
			writePage(w, http.StatusBadRequest, "Sign-in was cancelled. You can close this page.")
			return
		}
		if res.Code == "" {
			ls.deliver(callbackDelivery{res: res, err: errors.New("missing authorization code")})
			writePage(w, http.StatusBadRequest, "Missing authorization code.")
			return
		}
		ls.deliver(callbackDelivery{res: res})
		writePage(w, http.StatusOK, successMsg)
	})

	srv := &http.Server{Handler: mux, ReadHeaderTimeout: 10 * time.Second}
	ls.srv = srv
	go func() {
		_ = srv.Serve(ln)
	}()
	return ls, nil
}

// Wait blocks until one valid callback arrives, Close is called, or ctx is cancelled.
func (ls *LoopbackServer) Wait(ctx context.Context) (CallbackResult, error) {
	select {
	case d := <-ls.resultCh:
		return d.res, d.err
	default:
	}
	select {
	case d := <-ls.resultCh:
		return d.res, d.err
	case <-ls.closed:
		return CallbackResult{}, context.Canceled
	case <-ctx.Done():
		return CallbackResult{}, ctx.Err()
	}
}

// Close shuts down the loopback listener gracefully and unblocks any Wait call.
// Safe to call multiple times.
func (ls *LoopbackServer) Close() {
	if ls == nil {
		return
	}
	ls.once.Do(func() {
		if ls.closed != nil {
			close(ls.closed)
		}
		ls.deliver(callbackDelivery{err: context.Canceled})
		if ls.srv != nil {
			ctx, cancel := context.WithTimeout(context.Background(), time.Second)
			defer cancel()
			if ls.srv.Shutdown(ctx) != nil {
				_ = ls.srv.Close()
			}
		}
	})
}

func (ls *LoopbackServer) deliver(d callbackDelivery) {
	select {
	case ls.resultCh <- d:
	default:
	}
}

func writePage(w http.ResponseWriter, status int, msg string) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.WriteHeader(status)
	fmt.Fprintf(w, `<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Voxt</title><style>body{font-family:-apple-system,BlinkMacSystemFont,sans-serif;display:flex;align-items:center;justify-content:center;min-height:100vh;margin:0;background:#f5f5f7;color:#111}p{font-size:16px;font-weight:500;padding:0 24px;text-align:center}@media(prefers-color-scheme:dark){body{background:#141416;color:#f2f2f4}}</style></head><body><p>%s</p></body></html>`, html.EscapeString(msg))
}

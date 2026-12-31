package oauthpkce

import (
	"context"
	"crypto/sha256"
	"encoding/base64"
	"net/http"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestNewChallenge(t *testing.T) {
	c, err := NewChallenge()
	if err != nil {
		t.Fatalf("NewChallenge: %v", err)
	}
	if c.Verifier == "" || c.Challenge == "" || c.State == "" || c.Nonce == "" {
		t.Fatalf("expected all fields non-empty: %+v", c)
	}
	sum := sha256.Sum256([]byte(c.Verifier))
	want := base64.RawURLEncoding.EncodeToString(sum[:])
	if c.Challenge != want {
		t.Fatalf("challenge mismatch: got %q want %q", c.Challenge, want)
	}
	if strings.ContainsAny(c.Verifier+c.Challenge+c.State+c.Nonce, "+/=") {
		t.Fatalf("expected URL-safe unpadded base64 values: %+v", c)
	}
}

func TestNewHostID(t *testing.T) {
	id1, err := NewHostID()
	if err != nil {
		t.Fatalf("NewHostID: %v", err)
	}
	id2, err := NewHostID()
	if err != nil {
		t.Fatalf("NewHostID second: %v", err)
	}
	if !strings.HasPrefix(id1, "urn:uuid:") || len(id1) != len("urn:uuid:11111111-2222-3333-4444-555555555555") {
		t.Fatalf("unexpected host id format: %q", id1)
	}
	if id1 == id2 {
		t.Fatalf("expected unique host ids, both %q", id1)
	}
	if id1[len("urn:uuid:")+14] != '4' {
		t.Fatalf("expected UUID v4 version nibble '4': %q", id1)
	}
}

func TestLoopbackQueryStateOneShotAndClientID(t *testing.T) {
	srv, err := StartLoopback(LoopbackOptions{
		Path:           "/auth/callback",
		ExpectedState:  "st-valid-1",
		SuccessMessage: "ok-voxt",
		FailureMessage: "bad-voxt",
	})
	if err != nil {
		t.Fatalf("StartLoopback: %v", err)
	}
	defer srv.Close()

	// Wrong state must be rejected and MUST NOT claim the one-shot slot.
	resp, err := http.Get(srv.RedirectURI + "?code=wrong&state=st-wrong")
	if err != nil {
		t.Fatalf("wrong state get: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("wrong state status = %d, want 400", resp.StatusCode)
	}

	// Valid state succeeds and captures client_id and scope.
	resp, err = http.Get(srv.RedirectURI + "?code=good-code&state=st-valid-1&client_id=oaiapp_abc123&scope=openid+offline_access")
	if err != nil {
		t.Fatalf("valid state get: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("valid state status = %d, want 200", resp.StatusCode)
	}

	// Second valid callback must be rejected (one-shot).
	resp, err = http.Get(srv.RedirectURI + "?code=replay&state=st-valid-1")
	if err != nil {
		t.Fatalf("replay get: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("replay status = %d, want 400", resp.StatusCode)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	got, err := srv.Wait(ctx)
	if err != nil {
		t.Fatalf("Wait: %v", err)
	}
	if got.Code != "good-code" || got.State != "st-valid-1" || got.ClientID != "oaiapp_abc123" || got.Scope != "openid offline_access" {
		t.Fatalf("unexpected callback result: %+v", got)
	}
}

func TestLoopbackStateInPath(t *testing.T) {
	srv, err := StartLoopback(LoopbackOptions{
		Path:           "/auth/callback",
		ExpectedState:  "or-state-99",
		StateInPath:    true,
		SuccessMessage: "ok",
		FailureMessage: "bad",
	})
	if err != nil {
		t.Fatalf("StartLoopback: %v", err)
	}
	defer srv.Close()

	if !strings.HasSuffix(srv.RedirectURI, "/auth/callback/or-state-99") {
		t.Fatalf("expected path state in redirect URI, got %q", srv.RedirectURI)
	}

	// Wrong path suffix returns 404 and does not claim.
	base := strings.TrimSuffix(srv.RedirectURI, "/or-state-99")
	resp, err := http.Get(base + "/wrong-state?code=bad")
	if err != nil {
		t.Fatalf("wrong path get: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound && resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("wrong path status = %d, want 400/404", resp.StatusCode)
	}

	// Correct path suffix succeeds even without a state query param.
	resp, err = http.Get(srv.RedirectURI + "?code=or-code-77")
	if err != nil {
		t.Fatalf("valid path get: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("valid path status = %d, want 200", resp.StatusCode)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	got, err := srv.Wait(ctx)
	if err != nil {
		t.Fatalf("Wait: %v", err)
	}
	if got.Code != "or-code-77" || got.State != "or-state-99" {
		t.Fatalf("unexpected callback result: %+v", got)
	}
}

func TestParseCallbackInput(t *testing.T) {
	cases := []struct {
		name      string
		raw       string
		expected  string
		wantCode  string
		wantState string
		wantCID   string
		wantScope string
		wantErr   bool
	}{
		{
			name:      "full callback url with client_id",
			raw:       "http://127.0.0.1:1455/auth/callback?code=c1&state=s1&client_id=oaiapp_1&scope=openid+profile",
			expected:  "s1",
			wantCode:  "c1",
			wantState: "s1",
			wantCID:   "oaiapp_1",
			wantScope: "openid profile",
		},
		{
			name:      "path-embedded state",
			raw:       "http://127.0.0.1:50000/auth/callback/st-path-1?code=or-code-2",
			expected:  "st-path-1",
			wantCode:  "or-code-2",
			wantState: "st-path-1",
		},
		{
			name:     "path-embedded state mismatch",
			raw:      "http://127.0.0.1:50000/auth/callback/st-other?code=or-code-2",
			expected: "st-path-1",
			wantErr:  true,
		},
		{
			name:      "raw query string",
			raw:       "code=c3&state=s3&client_id=oaiapp_3",
			expected:  "s3",
			wantCode:  "c3",
			wantState: "s3",
			wantCID:   "oaiapp_3",
		},
		{
			name:      "code hash state",
			raw:       "c4#s4",
			expected:  "s4",
			wantCode:  "c4",
			wantState: "s4",
		},
		{
			name:     "bare code",
			raw:      "bare-code-5",
			expected: "s5",
			wantCode: "bare-code-5",
		},
		{
			name:     "state mismatch",
			raw:      "http://127.0.0.1:1455/auth/callback?code=c1&state=wrong",
			expected: "expected",
			wantErr:  true,
		},
		{
			name:     "error response",
			raw:      "http://127.0.0.1:1455/auth/callback?error=access_denied&error_description=cancelled",
			expected: "s1",
			wantErr:  true,
		},
		{
			name:     "empty input",
			raw:      "   ",
			expected: "s1",
			wantErr:  true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ParseCallbackInput(tc.raw, tc.expected)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got %+v", got)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got.Code != tc.wantCode || got.State != tc.wantState || got.ClientID != tc.wantCID || got.Scope != tc.wantScope {
				t.Fatalf("got %+v, want code=%q state=%q cid=%q scope=%q", got, tc.wantCode, tc.wantState, tc.wantCID, tc.wantScope)
			}
		})
	}
}

func TestLoopbackCloseUnblocksWaitImmediately(t *testing.T) {
	srv, err := StartLoopback(LoopbackOptions{
		Path:          "/auth/callback",
		ExpectedState: "st-cancel-1",
	})
	if err != nil {
		t.Fatalf("StartLoopback: %v", err)
	}

	ctx := newWaitingContext()
	errCh := make(chan error, 1)
	go func() {
		_, werr := srv.Wait(ctx)
		errCh <- werr
	}()

	<-ctx.waiting
	start := time.Now()
	srv.Close()

	select {
	case werr := <-errCh:
		elapsed := time.Since(start)
		if werr == nil {
			t.Fatalf("expected cancellation error after Close(), got nil")
		}
		if elapsed > 100*time.Millisecond {
			t.Fatalf("Wait took %v after Close(), want <100ms", elapsed)
		}
	case <-time.After(300 * time.Millisecond):
		t.Fatalf("Wait remained blocked >300ms after Close()")
	}
}

// waitingContext closes waiting when a wait first asks for Done, so a test can cancel a wait that has begun.
type waitingContext struct {
	context.Context
	once    sync.Once
	waiting chan struct{}
}

func newWaitingContext() *waitingContext {
	return &waitingContext{Context: context.Background(), waiting: make(chan struct{})}
}

func (c *waitingContext) Done() <-chan struct{} {
	c.once.Do(func() { close(c.waiting) })
	return c.Context.Done()
}

package voxtcore

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/codexauth"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
)

func encodeTestCodexItem(refresh, accountID, email string) string {
	raw, _ := json.Marshal(struct {
		V   int    `json:"v"`
		M   string `json:"m"`
		R   string `json:"r"`
		A   string `json:"a,omitempty"`
		E   string `json:"e,omitempty"`
		CID string `json:"cid"`
		Res string `json:"res"`
	}{
		V:   2,
		M:   codexauth.ModeSIWC,
		R:   refresh,
		A:   accountID,
		E:   email,
		CID: "oaiapp_test_1",
		Res: codexauth.SIWCResource,
	})
	return base64.RawURLEncoding.EncodeToString(raw)
}

func resetCodexCache() {
	codexCache.mu.Lock()
	codexCache.sessions = nil
	codexCache.mu.Unlock()
}

func TestIsProviderSignedOutAndErrorOf(t *testing.T) {
	signInErr := llm.SignInError("codex")
	if !isProviderSignedOut(signInErr) {
		t.Fatalf("isProviderSignedOut(%v) = false, want true", signInErr)
	}
	wrapped := fmt.Errorf("meeting summarize: %w", codexauth.ErrSignedOut)
	if !isProviderSignedOut(wrapped) {
		t.Fatalf("isProviderSignedOut(%v) = false, want true", wrapped)
	}

	got := errorOf(context.Background(), signInErr)
	if got.Code != CodeConfig || got.Field != FieldSignIn || got.Message != "ChatGPT (OpenAI) sign-in expired" {
		t.Fatalf("errorOf(llm.SignInError(codex)) = %+v, want code=%q field=%q message=%q", got, CodeConfig, FieldSignIn, "ChatGPT (OpenAI) sign-in expired")
	}
	gotWrapped := errorOf(context.Background(), wrapped)
	if gotWrapped.Code != CodeConfig || gotWrapped.Field != FieldSignIn || gotWrapped.Message != "ChatGPT (OpenAI) sign-in expired" {
		t.Fatalf("errorOf(wrapped ErrSignedOut) = %+v, want code=%q field=%q message=%q", gotWrapped, CodeConfig, FieldSignIn, "ChatGPT (OpenAI) sign-in expired")
	}

	futureErr := llm.SignInError("future_oauth")
	if !isProviderSignedOut(futureErr) {
		t.Fatalf("isProviderSignedOut(%v) = false, want true", futureErr)
	}
	gotFuture := errorOf(context.Background(), futureErr)
	if gotFuture.Code != CodeConfig || gotFuture.Field != FieldSignIn || gotFuture.Message != "future_oauth sign-in expired" {
		t.Fatalf("errorOf(llm.SignInError(future_oauth)) = %+v, want code=%q field=%q message=%q", gotFuture, CodeConfig, FieldSignIn, "future_oauth sign-in expired")
	}
}

func TestMeetingSummarizeStreamPollCodexSignInExpired(t *testing.T) {
	t.Cleanup(func() {
		codexEndpointsOverride = nil
		resetCodexCache()
	})
	resetCodexCache()

	tokenSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":"invalid_grant"}`))
	}))
	defer tokenSrv.Close()

	codexEndpointsOverride = &codexauth.Endpoints{
		Authorize: tokenSrv.URL + "/authorize",
		Token:     tokenSrv.URL + "/token",
	}

	apiSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
	}))
	defer apiSrv.Close()

	calls := &Calls{HTTP: apiSrv.Client()}
	startParams, _ := json.Marshal(MeetingSummaryRequest{
		Transcript: "Alice: let's ship Build 120 today.",
		Provider: Provider{
			Preset:  "codex",
			BaseURL: apiSrv.URL,
			Model:   "gpt-6.1-sol",
			Key:     encodeTestCodexItem("burned-refresh-token", "acct-1", "me@example.com"),
		},
	})
	startRes, startErr := decodeReply[MeetingSummaryStartResult](t, calls.Call("ms-codex-1", MethodMeetingSummarizeStart, startParams))
	if startErr != nil {
		t.Fatalf("start failed unexpectedly: %+v", startErr)
	}

	pollParams, _ := json.Marshal(MeetingSummaryPollRequest{JobID: startRes.JobID, AfterSeq: 0, WaitMS: 2000})
	poll, pollErr := decodeReply[MeetingSummaryPollResult](t, calls.Call("ms-codex-p1", MethodMeetingSummarizePoll, pollParams))
	if pollErr != nil {
		t.Fatalf("poll rpc error: %+v", pollErr)
	}
	if !poll.Done {
		t.Fatalf("expected poll.Done=true, got %+v", poll)
	}
	if poll.Error != "ChatGPT (OpenAI) sign-in expired" {
		t.Fatalf("poll.Error = %q, want %q", poll.Error, "ChatGPT (OpenAI) sign-in expired")
	}
	if poll.ErrorCode != CodeConfig || poll.ErrorField != FieldSignIn {
		t.Fatalf("poll error metadata = (code=%q, field=%q), want (code=%q, field=%q)", poll.ErrorCode, poll.ErrorField, CodeConfig, FieldSignIn)
	}
}

func TestSharedCodexSessionSurvivesMultiRotation(t *testing.T) {
	t.Cleanup(func() {
		codexEndpointsOverride = nil
		resetCodexCache()
	})
	resetCodexCache()

	var mu sync.Mutex
	var step int
	tokenSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		step++
		w.Header().Set("Content-Type", "application/json")
		switch step {
		case 1:
			_, _ = w.Write([]byte(`{"access_token":"acc-2","refresh_token":"R2","expires_in":3600}`))
		case 2:
			_, _ = w.Write([]byte(`{"access_token":"acc-3","refresh_token":"R3","expires_in":3600}`))
		default:
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":"invalid_grant"}`))
		}
	}))
	defer tokenSrv.Close()

	codexEndpointsOverride = &codexauth.Endpoints{
		Authorize: tokenSrv.URL + "/authorize",
		Token:     tokenSrv.URL + "/token",
	}

	client := tokenSrv.Client()
	r1 := encodeTestCodexItem("R1", "acct-multi", "multi@example.com")
	r2 := encodeTestCodexItem("R2", "acct-multi", "multi@example.com")
	r3 := encodeTestCodexItem("R3", "acct-multi", "multi@example.com")

	sess1, store1 := sharedCodexSession(r1, client)
	if _, err := sess1.Token(context.Background(), ""); err != nil {
		t.Fatalf("first refresh failed: %v", err)
	}
	if got := store1.rotatedFrom(r1); got != r2 {
		t.Fatalf("after first rotation got %q, want %q", got, r2)
	}

	// Second refresh (e.g. after 401 forced refresh with stale access token).
	if _, err := sess1.Token(context.Background(), "acc-2"); err != nil {
		t.Fatalf("second refresh failed: %v", err)
	}
	if got := store1.rotatedFrom(r2); got != r3 {
		t.Fatalf("after second rotation got %q, want %q", got, r3)
	}

	// A concurrent caller still holding intermediate R2 MUST reuse the live R3 session.
	sess2, store2 := sharedCodexSession(r2, client)
	if sess2 != sess1 {
		t.Fatalf("sharedCodexSession(R2) evicted live R3 session instead of reusing it")
	}
	if got := store2.rotatedFrom(r2); got != r3 {
		t.Fatalf("store2.rotatedFrom(R2) = %q, want %q", got, r3)
	}
	// Token call with stale="" must return cached acc-3 without re-hitting tokenSrv.
	cred, err := sess2.Token(context.Background(), "")
	if err != nil || cred.Access != "acc-3" {
		t.Fatalf("expected cached acc-3, got cred=%+v err=%v", cred, err)
	}
}

func TestProcessTranscribeDegradedCodexSignIn(t *testing.T) {
	t.Cleanup(func() {
		codexEndpointsOverride = nil
		resetCodexCache()
	})
	resetCodexCache()

	var refreshCalls atomic.Int32
	tokenSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		refreshCalls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":"invalid_grant"}`))
	}))
	defer tokenSrv.Close()

	codexEndpointsOverride = &codexauth.Endpoints{
		Authorize: tokenSrv.URL + "/authorize",
		Token:     tokenSrv.URL + "/token",
	}

	apiSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
	}))
	defer apiSrv.Close()

	res, err := Process(context.Background(), ProcessRequest{
		Task:         "transcribe",
		Text:         "Hello world this is a test.",
		MainLanguage: "en",
		Feature:      Feature{Cleanup: true},
		Provider: Provider{
			Preset:  "codex",
			BaseURL: apiSrv.URL,
			Model:   "gpt-6.1-sol",
			Key:     encodeTestCodexItem("burned", "acct-p", "p@example.com"),
		},
	}, apiSrv.Client())
	if err != nil && !errors.Is(err, codexauth.ErrSignedOut) {
		t.Fatalf("unexpected error: %v", err)
	}
	if !res.Degraded {
		t.Fatalf("expected degraded=true, got %+v", res)
	}
	if res.WarningField != FieldSignIn {
		t.Fatalf("res.WarningField = %q, want %q", res.WarningField, FieldSignIn)
	}
	if res.Warning != "ChatGPT (OpenAI) sign-in expired" || strings.Contains(res.Warning, "llm.sign_in") {
		t.Fatalf("res.Warning = %q, want %q", res.Warning, "ChatGPT (OpenAI) sign-in expired")
	}
}

func TestEvalAllLLMRPCsNeverLeakRawSignInError(t *testing.T) {
	t.Cleanup(func() {
		codexEndpointsOverride = nil
		resetCodexCache()
	})
	resetCodexCache()

	tokenSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":"invalid_grant"}`))
	}))
	defer tokenSrv.Close()

	codexEndpointsOverride = &codexauth.Endpoints{
		Authorize: tokenSrv.URL + "/authorize",
		Token:     tokenSrv.URL + "/token",
	}

	apiSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
	}))
	defer apiSrv.Close()

	burned := Provider{
		Preset:  "codex",
		BaseURL: apiSrv.URL,
		Model:   "gpt-6.1-sol",
		Key:     encodeTestCodexItem("burned-all", "acct-eval", "eval@example.com"),
	}
	calls := &Calls{HTTP: apiSrv.Client()}

	assertSignInError := func(name string, rpcErr *Error) {
		t.Helper()
		if rpcErr == nil {
			t.Fatalf("%s: expected error, got nil", name)
		}
		if strings.Contains(rpcErr.Message, "llm.sign_in") {
			t.Fatalf("%s: leaked raw llm.sign_in in %q", name, rpcErr.Message)
		}
		if rpcErr.Code != CodeConfig || rpcErr.Field != FieldSignIn || rpcErr.Message != "ChatGPT (OpenAI) sign-in expired" {
			t.Fatalf("%s: got %+v, want code=%q field=%q message=%q", name, rpcErr, CodeConfig, FieldSignIn, "ChatGPT (OpenAI) sign-in expired")
		}
	}

	// 1. process (rewrite)
	rwParams, _ := json.Marshal(ProcessRequest{Task: "rewrite", Text: "hello", Instruction: "polish", MainLanguage: "en", Provider: burned})
	_, rwErr := decodeReply[ProcessResult](t, calls.Call("eval-rw", MethodProcess, rwParams))
	assertSignInError("process.rewrite", rwErr)

	// 2. process (translate)
	trParams, _ := json.Marshal(ProcessRequest{Task: "translate", Text: "hello", TargetLanguage: "zh", MainLanguage: "en", Typed: true, Provider: burned})
	_, trErr := decodeReply[ProcessResult](t, calls.Call("eval-tr", MethodProcess, trParams))
	assertSignInError("process.translate", trErr)

	// 3. process (transcribe degraded)
	txParams, _ := json.Marshal(ProcessRequest{Task: "transcribe", Text: "hello world", MainLanguage: "en", Feature: Feature{Cleanup: true}, Provider: burned})
	txRes, txErr := decodeReply[ProcessResult](t, calls.Call("eval-tx", MethodProcess, txParams))
	if txErr != nil {
		assertSignInError("process.transcribe", txErr)
	} else {
		if !txRes.Degraded || txRes.WarningField != FieldSignIn || txRes.Warning != "ChatGPT (OpenAI) sign-in expired" || strings.Contains(txRes.Warning, "llm.sign_in") {
			t.Fatalf("process.transcribe degraded = %+v, want warningField=%q warning=%q", txRes, FieldSignIn, "ChatGPT (OpenAI) sign-in expired")
		}
	}

	// 4. provider.test
	tpParams, _ := json.Marshal(burned)
	_, tpErr := decodeReply[TestResult](t, calls.Call("eval-tp", MethodTestProvider, tpParams))
	assertSignInError("provider.test", tpErr)

	// 5. meeting.summarize (one-shot)
	msParams, _ := json.Marshal(MeetingSummaryRequest{Transcript: "Alice: let's review.", Provider: burned})
	_, msErr := decodeReply[MeetingSummaryResult](t, calls.Call("eval-ms", MethodMeetingSummarize, msParams))
	assertSignInError("meeting.summarize", msErr)

	// 6. meeting.summarize.start + poll
	startRes, startErr := decodeReply[MeetingSummaryStartResult](t, calls.Call("eval-ms-start", MethodMeetingSummarizeStart, msParams))
	if startErr != nil {
		t.Fatalf("meeting.summarize.start failed unexpectedly: %+v", startErr)
	}
	pollParams, _ := json.Marshal(MeetingSummaryPollRequest{JobID: startRes.JobID, AfterSeq: 0, WaitMS: 2000})
	pollRes, pollErr := decodeReply[MeetingSummaryPollResult](t, calls.Call("eval-ms-poll", MethodMeetingSummarizePoll, pollParams))
	if pollErr != nil {
		t.Fatalf("meeting.summarize.poll rpc error: %+v", pollErr)
	}
	if !pollRes.Done || pollRes.ErrorCode != CodeConfig || pollRes.ErrorField != FieldSignIn || pollRes.Error != "ChatGPT (OpenAI) sign-in expired" || strings.Contains(pollRes.Error, "llm.sign_in") {
		t.Fatalf("meeting.summarize.poll = %+v, want done=true errorCode=%q errorField=%q error=%q", pollRes, CodeConfig, FieldSignIn, "ChatGPT (OpenAI) sign-in expired")
	}

	// 7. meeting.followup
	mfParams, _ := json.Marshal(MeetingFollowUpRequest{Transcript: "Alice: budget is 100.", Question: "What is the budget?", Provider: burned})
	_, mfErr := decodeReply[MeetingFollowUpResult](t, calls.Call("eval-mf", MethodMeetingFollowUp, mfParams))
	assertSignInError("meeting.followup", mfErr)
}

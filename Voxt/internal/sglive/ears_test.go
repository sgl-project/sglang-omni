package sglive

import (
	"bytes"
	"context"
	"errors"
	"io"
	"mime/multipart"
	"net/http"
	"strings"
	"testing"
	"time"
)

// speech is the request that the gateway sends (Speech.transcribe in
// gateway/session/speech.py).
func speech(t *testing.T, ctx context.Context, address, wav string) *http.Request {
	t.Helper()
	var body bytes.Buffer
	form := multipart.NewWriter(&body)
	file, err := form.CreateFormFile("file", "utterance.wav")
	if err != nil {
		t.Fatal(err)
	}
	_, _ = io.WriteString(file, wav)
	_ = form.WriteField("model", "Qwen/Qwen3-ASR-1.7B")
	_ = form.WriteField("prompt", "SGLang, SGLive")
	_ = form.Close()
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, address+"/audio/transcriptions", &body)
	if err != nil {
		t.Fatal(err)
	}
	request.Header.Set("Content-Type", form.FormDataContentType())
	return request
}

func ask(t *testing.T, request *http.Request) (status int, answer string) {
	t.Helper()
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		t.Fatal(err)
	}
	defer response.Body.Close()
	data, err := io.ReadAll(response.Body)
	if err != nil {
		t.Fatal(err)
	}
	return response.StatusCode, strings.TrimSpace(string(data))
}

func TestEars(t *testing.T) {
	var logs []string
	recognize := func(_ context.Context, wav []byte, words string) (string, error) {
		if string(wav) == "bad" {
			return "", errors.New("no model")
		}
		return string(wav) + " with " + words, nil
	}
	ears, err := Listen(recognize, nil, func(_, m string) { logs = append(logs, m) })
	if err != nil {
		t.Fatal(err)
	}
	defer ears.Close()
	if status, answer := ask(t, speech(t, t.Context(), ears.Address, "stop")); status != 200 || answer != `{"text":"stop with SGLang, SGLive"}` {
		t.Errorf("answered %d %s", status, answer)
	}
	if status, answer := ask(t, speech(t, t.Context(), ears.Address, "bad")); status != 503 || strings.Contains(answer, "model") {
		t.Errorf("a failure: %d %s", status, answer)
	}

	secret := strings.Split(ears.Address, "/")[3]
	if len(secret) < 32 || !strings.HasPrefix(ears.Address, "http://127.0.0.1:") {
		t.Errorf("address %s", ears.Address)
	}
	for _, other := range []string{strings.Replace(ears.Address, secret, "guess", 1), strings.Replace(ears.Address, "/"+secret, "", 1)} {
		if status, _ := ask(t, speech(t, t.Context(), other, "stop")); status != 404 {
			t.Errorf("%s answered %d", other, status)
		}
	}
	broken := speech(t, t.Context(), ears.Address, "stop")
	broken.Header.Set("Content-Type", "text/plain")
	if status, _ := ask(t, broken); status != 400 {
		t.Errorf("a broken request: %d", status)
	}
	if said := strings.Join(logs, "\n"); len(logs) != 2 || strings.Contains(said, secret) {
		t.Errorf("logs: %s", said)
	}
	ears.Close()
	if response, err := http.DefaultClient.Do(speech(t, t.Context(), ears.Address, "stop")); err == nil {
		response.Body.Close()
		t.Error("it answers after its end")
	}
}

// TestEarsAreCancelled: the gateway drops a request by closing the connection.
func TestEarsAreCancelled(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	stopped := make(chan struct{})
	ears, err := Listen(func(ctx context.Context, _ []byte, _ string) (string, error) {
		cancel()
		<-ctx.Done()
		close(stopped)
		return "", ctx.Err()
	}, nil, func(_, m string) { t.Error("logged", m) })
	if err != nil {
		t.Fatal(err)
	}
	defer ears.Close()
	if response, err := http.DefaultClient.Do(speech(t, ctx, ears.Address, "long")); err == nil {
		response.Body.Close()
		t.Error("a dropped request was answered")
	}
	<-stopped
}

// TestEarsTimeOutOnce: the gateway sends speech again after a 503, but not after
// a 504, so a recognizer that hangs is waited for once.
func TestEarsTimeOutOnce(t *testing.T) {
	limit := earsLimit
	earsLimit = 20 * time.Millisecond
	t.Cleanup(func() { earsLimit = limit })
	ears, err := Listen(func(ctx context.Context, _ []byte, _ string) (string, error) {
		<-ctx.Done()
		return "", errors.New("no answer") // a recognizer need not pass on the cause
	}, nil, func(_, _ string) {})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(ears.Close)
	if status, answer := ask(t, speech(t, t.Context(), ears.Address, "long")); status != http.StatusGatewayTimeout {
		t.Errorf("answered %d %s", status, answer)
	}
}

// TestEarsPolish: a request comes back polished, or as it was said, and the log has
// none of the words.
func TestEarsPolish(t *testing.T) {
	var logs []string
	ears, err := Listen(nil, func(_ context.Context, words string) (string, error) {
		if words == "um stop" {
			return "", errors.New("the service refused: um stop")
		}
		return strings.TrimPrefix(words, "um "), nil
	}, func(_, m string) { logs = append(logs, m) })
	if err != nil {
		t.Fatal(err)
	}
	defer ears.Close()
	for _, test := range []struct {
		body, want string
		status     int
	}{
		{`{"text":"um open Notes"}`, `{"text":"open Notes"}`, 200},
		{`{"text":"um stop"}`, `{"text":"um stop"}`, 200},
		{`open`, "unreadable", 400},
	} {
		request, err := http.NewRequestWithContext(t.Context(), http.MethodPost, ears.Address+"/polish", strings.NewReader(test.body))
		if err != nil {
			t.Fatal(err)
		}
		if status, answer := ask(t, request); status != test.status || answer != test.want {
			t.Errorf("%s: %d %s", test.body, status, answer)
		}
	}
	if len(logs) != 1 || strings.Contains(logs[0], "stop") {
		t.Errorf("logs: %q", logs)
	}
}

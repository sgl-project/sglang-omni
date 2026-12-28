package llm

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"image/jpeg"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// seen names the colours of the picture in a chat request, left to right; ""
// for a request without one.
func seen(t *testing.T, body io.Reader) string {
	t.Helper()
	raw, _ := io.ReadAll(body)
	_, encoded, found := strings.Cut(string(raw), "data:image/jpeg;base64,")
	if !found {
		return ""
	}
	encoded, _, _ = strings.Cut(encoded, `"`)
	picture, err := jpeg.Decode(base64.NewDecoder(base64.StdEncoding, strings.NewReader(encoded)))
	if err != nil {
		t.Fatal(err)
	}
	at := func(x int) string {
		r, g, b, _ := picture.At(x, picture.Bounds().Dy()/2).RGBA()
		switch high := [3]bool{r > 0x6000, g > 0x6000, b > 0x6000}; high {
		case [3]bool{true, false, false}:
			return "red"
		case [3]bool{false, true, false}:
			return "green"
		case [3]bool{false, false, true}:
			return "blue"
		case [3]bool{true, true, false}:
			return "yellow"
		case [3]bool{false, false, false}:
			return "black"
		}
		return "white"
	}
	width := picture.Bounds().Dx()
	return at(width/4) + " and " + at(width*3/4)
}

func TestSight(t *testing.T) {
	refuse := func(status int, message string) func(string) (int, any) {
		return func(string) (int, any) { return status, map[string]any{"error": map[string]any{"message": message}} }
	}
	say := func(text string) func(string) (int, any) {
		return func(string) (int, any) { return 200, oaText(text) }
	}
	for name, tc := range map[string]struct {
		answer   func(colors string) (int, any)
		want     string
		requests int
	}{
		"sees":                   {func(colors string) (int, any) { return 200, oaText(strings.ToUpper(colors) + ".") }, "", 1},
		"thinks aloud first":     {func(colors string) (int, any) { return 200, oaText("<think>red? green? blue?</think>" + colors) }, "", 1},
		"cannot see and says so": {say("I cannot see any picture."), CodeNoImages, 1},
		"names every colour":     {say("red, green, blue, yellow, black, white"), CodeNoImages, 1},
		"takes only the text": {func(colors string) (int, any) {
			return map[bool]int{true: 200, false: 400}[colors == ""], oaText("red, blue")
		}, CodeNoImages, 2},
		"no route takes images":      {refuse(404, "No endpoints found that support image input"), CodeNoImages, 1},
		"refuses the text also":      {refuse(400, "max_tokens is too large"), CodeBadRequest, 2},
		"model is not there":         {refuse(404, "The model gpt-9 does not exist"), CodeModelNotFound, 1},
		"key refused":                {refuse(401, "Incorrect API key"), CodeAuth, 1},
		"key refused as bad request": {refuse(400, "API key not valid. Please pass a valid API key."), CodeAuth, 2},
	} {
		t.Run(name, func(t *testing.T) {
			requests := 0
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				requests++
				status, body := tc.answer(seen(t, r.Body))
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(status)
				_ = json.NewEncoder(w).Encode(body)
			}))
			defer srv.Close()
			_, err := Sight(context.Background(), NewOpenAI(presetAt(t, "openai", srv.URL), "sk", srv.Client()))
			if Code(err) != tc.want || requests != tc.requests {
				t.Fatalf("error %v after %d requests, want %q after %d", err, requests, tc.want, tc.requests)
			}
		})
	}

	f := newFakeServer(t, jsonReply(200, oaText("unused")))
	b := NewOpenAI(presetAt(t, "openai", f.srv.URL), "sk", f.srv.Client())
	late, cancel := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
	defer cancel()
	if _, err := Sight(late, b); Code(err) != CodeTimeout {
		t.Fatalf("no answer in time: %v", err)
	}
	f.srv.Close()
	if _, err := Sight(context.Background(), b); Code(err) != CodeNetwork {
		t.Fatalf("no server: %v", err)
	}
}

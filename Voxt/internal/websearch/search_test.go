package websearch

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

type transport func(*http.Request) (*http.Response, error)

func (f transport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestCitedSearch(t *testing.T) {
	for _, service := range []string{"OpenAI", "Gemini", "DeepSeek", "Grok", "Perplexity"} {
		t.Run(service, func(t *testing.T) {
			c := Client{HTTP: &http.Client{Transport: transport(func(req *http.Request) (*http.Response, error) {
				var body object
				if err := json.NewDecoder(req.Body).Decode(&body); err != nil {
					t.Fatal(err)
				}
				if !strings.Contains(body["input"].(string), "prior") {
					t.Fatal(body)
				}
				key := req.Header.Get("Authorization")
				if service == "Gemini" {
					key = req.Header.Get("x-goog-api-key")
				}
				if !strings.HasSuffix(key, "test-key") {
					t.Fatal("missing key")
				}
				data := `{"output":[{"type":"message","content":[{"type":"output_text","text":"你好。","annotations":[{"url":"https://example.com","end_index":2},{"url":"file:///tmp/a","end_index":3}]}]}]}`
				if service == "Gemini" {
					data = strings.NewReplacer("output_text", "text", "output", "steps", "message", "model_output").Replace(data)
				}
				if service == "Perplexity" {
					data = `{"output":[{"type":"search_results","results":[{"title":"Example","url":"https://example.com"}]},{"type":"message","content":[{"type":"output_text","text":"你好[1]。"}]}]}`
				}
				return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(data))}, nil
			})}}
			turn, e := c.Search(context.Background(), Request{Config: Config{Service: service, Model: "test"}, Query: "next", Previous: []Turn{{Question: "prior"}}}, "test-key")
			if e != nil || turn.Answer != "你好[1]。" || len(turn.Sources) != 1 {
				t.Fatalf("%+v %v", turn, e)
			}
		})
	}
}

func TestPairedSearch(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body object
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil || body["query"] != "small laptop" || len(body) != 2 {
			t.Error("wrong query", body)
		}
		io.WriteString(w, `{"results":[{"url":"javascript:alert(1)"},{"url":"https://example.org","title":"Laptop","content":"lightweight"}]}`)
	}))
	defer srv.Close()
	c := Client{Answer: func(ctx context.Context, id, p string) (string, error) {
		if id != "local" {
			t.Fatal(id)
		}
		if strings.Contains(p, "standalone") {
			return "small laptop", nil
		}
		if !strings.Contains(p, "lightweight") || strings.Contains(p, "javascript:") {
			t.Fatal(p)
		}
		return "Air [1]", nil
	}}
	r := Request{Config: Config{Service: "Custom", Model: "local", Endpoint: srv.URL}, Query: "which?", Previous: []Turn{{Question: "laptops"}}}
	v, e := c.Search(context.Background(), r, "")
	if e != nil || v.Answer != "Air [1]" || len(v.Sources) != 1 {
		t.Fatal(v, e)
	}
	r.Endpoint = "http://example.org"
	if _, e = c.Search(context.Background(), r, ""); e != ErrConfig {
		t.Fatal(e)
	}
	r.Service = "Tavily"
	if _, e = c.Search(context.Background(), r, ""); e != ErrConfig {
		t.Fatal(e)
	}
}

func TestSearchErrors(t *testing.T) {
	// With an actual Location, the standard client would forward a 307 POST.
	calls := 0
	c := Client{HTTP: &http.Client{Transport: transport(func(req *http.Request) (*http.Response, error) {
		calls++
		if calls != 1 {
			t.Fatal("search followed a redirect")
		}
		return &http.Response{StatusCode: 307, Header: http.Header{"Location": []string{"https://other.example/"}}, Body: io.NopCloser(strings.NewReader(""))}, nil
	})}}
	r := Request{Config: Config{Service: "Custom", Endpoint: "https://example.org/", Model: "test"}, Query: "question"}
	c.Answer = func(context.Context, string, string) (string, error) {
		t.Fatal("unexpected answer request")
		return "", nil
	}
	if _, err := c.Search(context.Background(), r, "test-key"); err != ErrNetwork || calls != 1 {
		t.Fatalf("redirect: calls=%d err=%v", calls, err)
	}
	for _, bad := range []string{"https://user:password@example.org", "https://example.org?key=test", "https://example.org/#key", "http://example.org"} {
		r.Endpoint = bad
		if _, err := c.Search(context.Background(), r, "test-key"); err != ErrConfig {
			t.Fatal(bad, err)
		}
	}

	for code, want := range map[int]error{200: ErrSources, 302: ErrNetwork, 401: ErrAuth, 429: ErrQuota, 500: ErrNetwork} {
		c := Client{HTTP: &http.Client{Transport: transport(func(*http.Request) (*http.Response, error) {
			return &http.Response{StatusCode: code, Body: io.NopCloser(strings.NewReader("{}"))}, nil
		})}}
		if _, err := c.Search(context.Background(), Request{Config: Config{Service: "OpenAI", Model: "model"}, Query: "hello"}, "token"); err != want {
			t.Fatal(code, err)
		}
	}
}

func TestNestedCitations(t *testing.T) {
	var r response
	if err := json.Unmarshal([]byte(`{"output":[{"type":"message","content":[{"type":"output_text","text":"A B","annotations":[{"url_citation":{"url":"https://example.org/a","end_index":1}},{"url":"https://example.org/a","end_index":3}]}]}]}`), &r); err != nil {
		t.Fatal(err)
	}
	var turn Turn
	turn.read(r)
	if turn.Answer != "A[1] B[1]" || len(turn.Sources) != 1 {
		t.Fatal(turn)
	}
}

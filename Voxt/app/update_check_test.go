//go:build updatecheck

package main

import (
	"net/http"
	"slices"
	"testing"
)

type roundTrip func(*http.Request) (*http.Response, error)

func (f roundTrip) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestUpdateCheckSendsTheTokenOnlyToGitHubAPI(t *testing.T) {
	var got []string
	old := http.DefaultTransport
	t.Cleanup(func() { http.DefaultTransport = old })
	http.DefaultTransport = roundTrip(func(r *http.Request) (*http.Response, error) {
		got = append(got, r.URL.Host+" "+r.Header.Get("Authorization"))
		return &http.Response{StatusCode: http.StatusOK, Body: http.NoBody, Request: r}, nil
	})
	t.Setenv("GH_TOKEN", "t0ken")
	installGitHubAPIAuth()
	for _, u := range []string{
		"https://api.github.com/repos/sgl-project/sglang-omni/releases?per_page=100&page=1",
		"https://github.com/sgl-project/sglang-omni/releases/download/voxt-v2.1.5/update-darwin-arm64.json",
	} {
		res, err := http.Get(u)
		if err != nil {
			t.Fatal(err)
		}
		res.Body.Close()
	}
	if want := []string{"api.github.com Bearer t0ken", "github.com "}; !slices.Equal(got, want) {
		t.Errorf("requests %q, want %q", got, want)
	}
}

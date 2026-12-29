package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

func projectFeedsForTest(t *testing.T, mode *atomic.Int32, calls *atomic.Int32) [activityCount]string {
	t.Helper()
	win := installerFixture(t, "2.2.1-beta.20261224.4")
	mac := ghRelease{Tag: "voxt-v2.2.1-beta.20261229.713", Page: "https://invalid.example/replace-me"}
	var commit projectCommit
	commit.SHA = strings.Repeat("b", 40)
	commit.Commit.Message = "[Voxt] Save\u202e local changes\nPrivate body is omitted"
	commit.Commit.Committer.Date = time.Now().UTC().Add(-time.Minute)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		if r.Header.Get("Authorization") != "" || r.Method != "GET" {
			t.Error("unexpected private request")
		}
		if r.URL.Path == "/2" {
			switch mode.Load() {
			case 1:
				w.WriteHeader(http.StatusServiceUnavailable)
				return
			case 2:
				w.WriteHeader(http.StatusTooManyRequests)
				return
			}
		}
		if r.Header.Get("If-None-Match") == "\"feed\"" {
			w.WriteHeader(http.StatusNotModified)
			return
		}
		w.Header().Set("ETag", "\"feed\"")
		if r.URL.Path == "/0" {
			_ = json.NewEncoder(w).Encode([]ghRelease{mac, win})
			return
		}
		_ = json.NewEncoder(w).Encode([]projectCommit{{SHA: "../bad"}, commit})
	}))
	t.Cleanup(srv.Close)
	var feeds [activityCount]string
	for i := range feeds {
		feeds[i] = fmt.Sprintf("%s/%d", srv.URL, i)
	}
	return feeds
}

func TestProjectActivityInAbout(t *testing.T) {
	a, _, tt := newTestApp(t)
	var mode, calls atomic.Int32
	a.projectWatch.feeds = projectFeedsForTest(t, &mode, &calls)
	tt.SetSize(windowWidth, 2400)
	a.navigate("/settings/about")
	frames(tt)
	if !has(tt, "Show changes") || calls.Load() != 0 {
		t.Fatal("GitHub must stay idle until opened")
	}
	click(t, tt, "Show changes")
	if !has(tt, "Stop following") || !has(tt, "Refresh now") || !has(tt, "Mac release") ||
		!has(tt, "Windows release") || !has(tt, "2.2.1-beta.20261229.713") || !has(tt, "2.2.1-beta.20261224.4") {
		t.Fatalf("missing feeds: %q", firstTexts(tt))
	}
	model := a.updatesSettingsModel(time.Now()).Activity
	if calls.Load() != activityCount || model == nil || len(model.Rows) != activityCount+1 || model.Busy {
		t.Fatalf("initial view: %+v (calls %d)", model, calls.Load())
	}
	for i, row := range model.Rows {
		prefix := projectWeb + "/"
		if i == activityCount {
			prefix = mlxWeb + "/"
		}
		if !strings.HasPrefix(row.Address, prefix) || strings.ContainsAny(row.Detail, "\n\u202e") || strings.Contains(row.Detail, "Private body") {
			t.Fatalf("unsafe entry: %+v", row)
		}
	}
	click(t, tt, "Refresh now")
	if calls.Load() != 2*activityCount || !has(tt, "2.2.1-beta.20261229.713") {
		t.Fatal("304 lost cached entries")
	}
	click(t, tt, "Stop following")
	a.refreshProjectActivity()
	if a.projectWatch.open || calls.Load() != 2*activityCount || a.updatesSettingsModel(time.Now()).Activity != nil {
		t.Fatal("stopped panel must stay idle")
	}
	a.showProjectActivity(true)
	count := calls.Load()
	a.loadProjectActivity(true)
	if calls.Load()-count != activityCount-1 {
		t.Error("automatic query did not reuse the external MLX result")
	}
	a.navigate("/settings/meetings")
	if a.projectWatch.open || a.projectWatch.cancel != nil {
		t.Fatal("panel still running off About")
	}
}

func TestProjectActivityRetainsGoodData(t *testing.T) {
	var mode, calls atomic.Int32
	feeds := projectFeedsForTest(t, &mode, &calls)
	read := func(previous projectPages) (projectPages, bool) {
		return readProjectActivity(t.Context(), &http.Client{Timeout: time.Second}, "Voxt/test", feeds, previous)
	}
	first, limited := read(projectPages{})
	if limited || first[2].offline {
		t.Fatal("initial load")
	}
	mode.Store(1)
	next, limited := read(first)
	if limited || !next[2].offline || next[0].offline || len(next[2].items) != 1 || next[2].items[0] != first[2].items[0] || !next[2].checked.Equal(first[2].checked) {
		t.Fatalf("failed list replaced a good cache: %+v", next[2])
	}
	mode.Store(2)
	a, _, _ := newTestApp(t)
	a.projectWatch.feeds = feeds
	a.showProjectActivity(true)
	before := calls.Load()
	a.refreshProjectActivity()
	view := a.projectWatch.view(i18n.NewTranslator("en"), time.Now())
	if !view.Limited || before != calls.Load() {
		t.Fatal("rate limit did not pause refreshes")
	}
	a.showProjectActivity(false)
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	off, _ := readProjectActivity(ctx, http.DefaultClient, "Voxt/test", feeds, first)
	if !off[0].offline || off[0].etag != first[0].etag {
		t.Fatal("cancellation discarded release cache")
	}
}

func TestActivityRejectsOversizedResponse(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("[]         "))
	}))
	defer srv.Close()
	if _, _, err := fetchProjectList[projectCommit](t.Context(), srv.Client(), srv.URL, "Voxt/test", "", 5); err == nil {
		t.Fatal("accepted over-limit feed")
	}
	v := buildReleaseViewState(i18n.NewTranslator("en"), releaseViewStateInput{Available: true, Done: true, MissingInstaller: true})
	if v.Title != "No matching Windows installer" || v.Download != "" {
		t.Fatal("claimed a Windows release without a verified asset")
	}
}

func TestProjectActivityLive(t *testing.T) {
	if os.Getenv("VOXTNEW_LIVE_RELEASES") == "" {
		t.Skip("requires public GitHub")
	}
	pages, limited := readProjectActivity(t.Context(), &http.Client{Timeout: 20 * time.Second}, "Voxt/2.2.1", projectFeeds, projectPages{})
	if limited {
		t.Fatal("GitHub rate limit")
	}
	for i, page := range pages {
		if page.offline || len(page.items) == 0 {
			t.Errorf("feed %d unavailable", i)
			continue
		}
		for _, row := range page.items {
			t.Logf("feed %d: %s %s", i, row.subject, row.address)
		}
	}
}
